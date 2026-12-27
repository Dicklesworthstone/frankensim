//! Continuous multi-agent crew, `20.5" x 26"` speed-rack & dynamic door-swing
//! spatial-contact simulation engine.
//!
//! Zero hardcoded `yield_sec` formulas and zero aisle-width lookup tables:
//! aisle yielding, rack negotiation, and doorway congestion dwell emerge
//! directly from continuous swept capsule-vs-OBB-vs-door-arc contact geometry,
//! `fs-contact` broad-phase pruning, non-holonomic caster curvature limits,
//! pan-load inertia, and physical sheet-pan extraction clearance.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use fs_contact::broad_phase::SweepItem;
use fs_exec::CancelGate;
use fs_math::det;

use crate::kitchen_flow::geometry::{
    BROAD_PHASE_PADDING_M, DoorGeometry, Obb2D, SIDE_ON_M, SPEED_RACK_LENGTH_M, Vec2,
    circle_vs_circle_penetration, circle_vs_obb_penetration, circle_vs_room_walls_penetration,
    make_broad_phase_item, obb_vs_obb_penetration, obb_vs_room_walls_penetration,
    run_kitchen_broad_phase, shortest_angle_delta, swept_circle_vs_circle_penetration,
    swept_circle_vs_obb_penetration, swept_obb_vs_circle_penetration, swept_obb_vs_obb_penetration,
    wrap_angle_rad,
};
use crate::kitchen_flow::replay::{
    CongestionContourGridV1, ReplayActorSample, ReplayDoorSample, ReplayFrameV1, ReplayRackSample,
    ReplayThermalZoneSample, SimReplayPayloadV1, is_valid_generic_archetype_id,
    validate_clean_wire_identifier,
};
use crate::kitchen_flow::tropical::{TropicalTaskDag, deterministic_percentile_u64};
use crate::kitchen_flow::{
    ConflictEventKind, DEFAULT_STRIDE_LENGTH_M, DoorThermalTrace, ERGONOMIC_ESTIMATOR_DISPERSION,
    ERGONOMIC_ESTIMATOR_ID, ERGONOMIC_EVIDENCE_COLOR, ERGONOMIC_NO_CLAIM, ErgonomicTorqueSummary,
    JOULES_PER_BTU, KitchenFlowError, KitchenLayout, KitchenSpatialOutcome,
    MAX_ADMITTED_PENETRATION_MM, RealizedTaskMetrics, STANDARD_GRAVITY_M_S2, SpatialConflictEvent,
    SpatialSimConfig, SpatialSimReport, StationOccupancySeries, estimate_lumbar_torque_nm,
    evaluate_door_infiltration, saturation_vapor_pressure_pa,
};

/// Handle clearance gap [m] between a cook's bounding cylinder and the rear of a speed rack.
const RACK_HANDLE_GAP_M: f64 = 0.06;

/// Arrival tolerance [m] to station service points and intermediate waypoints.
const WAYPOINT_REACH_M: f64 = 0.14;

/// Walking speed while passing somebody side-on, as a share of the usual one. An assumption.
const SIDE_ON_PACE: f64 = 0.5;

/// How near somebody is whom a person starts to pass side-on [m].
const PASSES_WITHIN_M: f64 = 1.2;

/// Maximum navigation grid cells admitted (guards RULE 1.1 memory & latency).
const MAX_NAV_GRID_CELLS: usize = 50_000;

/// Maximum simulation ticks admitted in one call (e.g. > 24 h at 0.25 s).
const MAX_SIM_TICKS: u64 = 400_000;

/// Broad-phase ID namespace bases (disjoint, deterministic).
const BP_COOK_BASE: u64 = 1_000;
const BP_RACK_BASE: u64 = 10_000;
const BP_DOOR_BASE: u64 = 20_000;
const BP_FIXTURE_BASE: u64 = 30_000;

// ===========================================================================
// Static Navigation Grid (A* with 8-connected non-corner-cutting + smoothing)
// ===========================================================================

struct NavGrid {
    nx: usize,
    ny: usize,
    cell_m: f64,
    cook_walkable: Vec<bool>,
    rack_walkable: Vec<bool>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct AStarEntry {
    f_mm: u64,
    g_mm: u64,
    cell: usize,
}

impl Ord for AStarEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .f_mm
            .cmp(&self.f_mm)
            .then_with(|| other.g_mm.cmp(&self.g_mm))
            .then_with(|| other.cell.cmp(&self.cell))
    }
}

impl PartialOrd for AStarEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl NavGrid {
    fn build(layout: &KitchenLayout, cell_m: f64) -> Result<Self, KitchenFlowError> {
        let nx = ((layout.room_width_m / cell_m).ceil() as usize).max(2);
        let ny = ((layout.room_depth_m / cell_m).ceil() as usize).max(2);
        if nx.saturating_mul(ny) > MAX_NAV_GRID_CELLS {
            return Err(KitchenFlowError::InvalidSpec {
                field: "nav_grid_cell_m",
                detail: format!(
                    "navigation grid {nx}x{ny} exceeds ceiling {MAX_NAV_GRID_CELLS}; increase nav_grid_cell_m"
                ),
            });
        }
        let max_cook_r = layout
            .cooks
            .iter()
            .map(|c| c.radius_m)
            .fold(0.24_f64, f64::max);
        let max_rack_half_w = layout
            .racks
            .iter()
            .map(|r| 0.5 * r.width_m)
            .fold(0.260_35_f64, f64::max);

        let cook_margin = max_cook_r + 0.005;
        let rack_margin = max_rack_half_w + 0.005;

        let mut cook_walkable = vec![true; nx * ny];
        let mut rack_walkable = vec![true; nx * ny];

        for iy in 0..ny {
            let cy = (iy as f64 + 0.5) * cell_m;
            for ix in 0..nx {
                let cx = (ix as f64 + 0.5) * cell_m;
                let p = Vec2::new(cx, cy);
                let idx = iy * nx + ix;

                let c_wall = circle_vs_room_walls_penetration(
                    p,
                    cook_margin,
                    layout.room_width_m,
                    layout.room_depth_m,
                );
                let r_wall = circle_vs_room_walls_penetration(
                    p,
                    rack_margin,
                    layout.room_width_m,
                    layout.room_depth_m,
                );
                if c_wall > 0.0 {
                    cook_walkable[idx] = false;
                }
                if r_wall > 0.0 {
                    rack_walkable[idx] = false;
                }
                for fix in &layout.fixtures {
                    if cook_walkable[idx]
                        && circle_vs_obb_penetration(p, cook_margin, fix.bounds) > 0.0
                    {
                        cook_walkable[idx] = false;
                    }
                    if rack_walkable[idx]
                        && circle_vs_obb_penetration(p, rack_margin, fix.bounds) > 0.0
                    {
                        rack_walkable[idx] = false;
                    }
                    if !cook_walkable[idx] && !rack_walkable[idx] {
                        break;
                    }
                }
            }
        }

        Ok(Self {
            nx,
            ny,
            cell_m,
            cook_walkable,
            rack_walkable,
        })
    }

    fn cell_center(&self, ix: usize, iy: usize) -> Vec2 {
        Vec2::new(
            (ix as f64 + 0.5) * self.cell_m,
            (iy as f64 + 0.5) * self.cell_m,
        )
    }

    fn is_walkable_pos(&self, p: Vec2, for_rack: bool) -> bool {
        let ix = (p.x / self.cell_m).floor() as isize;
        let iy = (p.y / self.cell_m).floor() as isize;
        if ix < 0 || iy < 0 || ix >= self.nx as isize || iy >= self.ny as isize {
            return false;
        }
        let idx = (iy as usize) * self.nx + (ix as usize);
        if for_rack {
            self.rack_walkable[idx]
        } else {
            self.cook_walkable[idx]
        }
    }

    fn nearest_walkable(&self, p: Vec2, for_rack: bool) -> Option<(usize, usize)> {
        let walkable = if for_rack {
            &self.rack_walkable
        } else {
            &self.cook_walkable
        };
        let cx = ((p.x / self.cell_m).floor() as isize).clamp(0, self.nx as isize - 1) as usize;
        let cy = ((p.y / self.cell_m).floor() as isize).clamp(0, self.ny as isize - 1) as usize;
        if walkable[cy * self.nx + cx] {
            return Some((cx, cy));
        }
        let mut best: Option<(usize, usize, f64)> = None;
        for rad in 1..=5isize {
            for dy in -rad..=rad {
                for dx in -rad..=rad {
                    let nx_i = cx as isize + dx;
                    let ny_i = cy as isize + dy;
                    if nx_i < 0 || ny_i < 0 || nx_i >= self.nx as isize || ny_i >= self.ny as isize
                    {
                        continue;
                    }
                    let ix = nx_i as usize;
                    let iy = ny_i as usize;
                    if !walkable[iy * self.nx + ix] {
                        continue;
                    }
                    let d2 = self.cell_center(ix, iy).sub(p).norm_sq();
                    if best.is_none_or(|(_, _, bd2)| d2 < bd2) {
                        best = Some((ix, iy, d2));
                    }
                }
            }
            if let Some((ix, iy, _)) = best {
                return Some((ix, iy));
            }
        }
        None
    }

    /// Refuse a task whose cook has no way from where they start to its station.
    fn check_every_way(&self, layout: &KitchenLayout) -> Result<(), KitchenFlowError> {
        // The number of the connected floor each cell belongs to; 0 where nobody can stand.
        let mut floor = vec![0usize; self.nx * self.ny];
        let mut floors = 0;
        for first in 0..floor.len() {
            if floor[first] != 0 || !self.cook_walkable[first] {
                continue;
            }
            floors += 1;
            floor[first] = floors;
            let mut open = vec![first];
            while let Some(cell) = open.pop() {
                let (x, y) = (cell % self.nx, cell / self.nx);
                let beside = [
                    (x > 0).then(|| cell - 1),
                    (x + 1 < self.nx).then(|| cell + 1),
                    (y > 0).then(|| cell - self.nx),
                    (y + 1 < self.ny).then(|| cell + self.nx),
                ];
                for next in beside.into_iter().flatten() {
                    if floor[next] == 0 && self.cook_walkable[next] {
                        floor[next] = floors;
                        open.push(next);
                    }
                }
            }
        }
        let floor_at = |p: Vec2| {
            self.nearest_walkable(p, false)
                .map(|(x, y)| floor[y * self.nx + x])
        };
        for task in &layout.tasks {
            let cook = &layout.cooks[task.assigned_cook];
            let Some(station) = layout
                .fixtures
                .iter()
                .find(|f| f.fixture_id == task.station_fixture_id)
            else {
                continue;
            };
            let to = floor_at(station.service_point);
            if to.is_none() || to != floor_at(cook.start_pos) {
                return Err(KitchenFlowError::InvalidSpec {
                    field: "layout.tasks",
                    detail: format!(
                        "task {}: {} cannot walk to {}; every way there is narrower than {:.2} m",
                        task.task_id,
                        cook.cook_id,
                        station.fixture_id,
                        2.0 * cook.radius_m
                    ),
                });
            }
        }
        Ok(())
    }

    fn plan_waypoints(
        &self,
        start: Vec2,
        goal: Vec2,
        for_rack: bool,
        clearance_r: f64,
        layout: &KitchenLayout,
        soft_blockers: &[(Vec2, f64)],
    ) -> Vec<Vec2> {
        let Some((sx, sy)) = self.nearest_walkable(start, for_rack) else {
            return vec![goal];
        };
        let Some((gx, gy)) = self.nearest_walkable(goal, for_rack) else {
            return vec![goal];
        };
        if sx == gx && sy == gy {
            return vec![goal];
        }

        let walkable = if for_rack {
            &self.rack_walkable
        } else {
            &self.cook_walkable
        };
        let total = self.nx * self.ny;
        let start_idx = sy * self.nx + sx;
        let goal_idx = gy * self.nx + gx;

        let mut g_score = vec![u64::MAX; total];
        let mut came_from = vec![usize::MAX; total];
        let mut heap = BinaryHeap::new();

        let step_ortho_mm = (self.cell_m * 1000.0).round() as u64;
        let step_diag_mm = (self.cell_m * det::sqrt(2.0) * 1000.0).round() as u64;

        let heuristic = |ix: usize, iy: usize| -> u64 {
            let dx = (ix as f64 - gx as f64) * self.cell_m;
            let dy = (iy as f64 - gy as f64) * self.cell_m;
            (det::hypot(dx, dy) * 1000.0).round() as u64
        };

        g_score[start_idx] = 0;
        heap.push(AStarEntry {
            f_mm: heuristic(sx, sy),
            g_mm: 0,
            cell: start_idx,
        });

        let dirs: [(isize, isize, u64); 8] = [
            (1, 0, step_ortho_mm),
            (-1, 0, step_ortho_mm),
            (0, 1, step_ortho_mm),
            (0, -1, step_ortho_mm),
            (1, 1, step_diag_mm),
            (1, -1, step_diag_mm),
            (-1, 1, step_diag_mm),
            (-1, -1, step_diag_mm),
        ];

        while let Some(cur) = heap.pop() {
            if cur.cell == goal_idx {
                break;
            }
            if cur.g_mm > g_score[cur.cell] {
                continue;
            }
            let cx = cur.cell % self.nx;
            let cy = cur.cell / self.nx;
            for (dx, dy, base_cost) in dirs {
                let nx_i = cx as isize + dx;
                let ny_i = cy as isize + dy;
                if nx_i < 0 || ny_i < 0 || nx_i >= self.nx as isize || ny_i >= self.ny as isize {
                    continue;
                }
                let nix = nx_i as usize;
                let niy = ny_i as usize;
                let nidx = niy * self.nx + nix;
                if !walkable[nidx] {
                    continue;
                }
                // Prevent diagonal corner cutting around fixture corners.
                if dx != 0 && dy != 0 {
                    let adj1 = cy * self.nx + nix;
                    let adj2 = niy * self.nx + cx;
                    if !walkable[adj1] || !walkable[adj2] {
                        continue;
                    }
                }
                let mut penalty = 0u64;
                if !soft_blockers.is_empty() {
                    let nc = self.cell_center(nix, niy);
                    for &(bp, br) in soft_blockers {
                        if nc.distance_to(bp) < br + clearance_r {
                            // Strongly prefer any unobstructed alternate corridor (e.g. detouring
                            // around a 4-6 m island counter) over walking into a parked speed rack
                            // or stationary cook that physically plugs a 48" aisle.
                            penalty = penalty.saturating_add(step_ortho_mm * 200);
                        }
                    }
                }
                let tent_g = cur.g_mm.saturating_add(base_cost).saturating_add(penalty);
                if tent_g < g_score[nidx] {
                    g_score[nidx] = tent_g;
                    came_from[nidx] = cur.cell;
                    heap.push(AStarEntry {
                        f_mm: tent_g.saturating_add(heuristic(nix, niy)),
                        g_mm: tent_g,
                        cell: nidx,
                    });
                }
            }
        }

        if came_from[goal_idx] == usize::MAX {
            return vec![goal];
        }

        let mut rev = Vec::new();
        let mut cur = goal_idx;
        while cur != start_idx && cur != usize::MAX {
            rev.push(self.cell_center(cur % self.nx, cur / self.nx));
            cur = came_from[cur];
        }
        rev.reverse();

        // String-pull / line-of-sight smoothing against static fixtures & walls.
        let mut smoothed = Vec::new();
        let mut anchor = start;
        let mut i = 0usize;
        while i < rev.len() {
            let mut farthest = i;
            for j in (i + 1..rev.len()).rev() {
                if static_segment_clear(anchor, rev[j], clearance_r, layout)
                    && (soft_blockers.is_empty()
                        || !segment_hits_soft_blockers(anchor, rev[j], clearance_r, soft_blockers))
                {
                    farthest = j;
                    break;
                }
            }
            smoothed.push(rev[farthest]);
            anchor = rev[farthest];
            i = farthest + 1;
        }
        if smoothed
            .last()
            .is_none_or(|last| last.distance_to(goal) > 0.03)
        {
            smoothed.push(goal);
        }
        smoothed
    }
}

fn static_segment_clear(a: Vec2, b: Vec2, radius_m: f64, layout: &KitchenLayout) -> bool {
    if circle_vs_room_walls_penetration(a, radius_m, layout.room_width_m, layout.room_depth_m) > 0.0
        || circle_vs_room_walls_penetration(b, radius_m, layout.room_width_m, layout.room_depth_m)
            > 0.0
    {
        return false;
    }
    for fix in &layout.fixtures {
        if swept_circle_vs_obb_penetration(a, b, radius_m, fix.bounds) > 0.0 {
            return false;
        }
    }
    true
}

fn segment_hits_soft_blockers(
    a: Vec2,
    b: Vec2,
    radius_m: f64,
    soft_blockers: &[(Vec2, f64)],
) -> bool {
    for &(bp, br) in soft_blockers {
        if swept_circle_vs_circle_penetration(a, b, radius_m, bp, br) > 0.0 {
            return true;
        }
    }
    false
}

// ===========================================================================
// Runtime Actor, Rack & Door State
// ===========================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CookPhase {
    Idle,
    FetchRack {
        task_idx: usize,
        rack_idx: usize,
    },
    TransitToStation {
        task_idx: usize,
    },
    WaitStation {
        task_idx: usize,
    },
    OpenDoor {
        task_idx: usize,
        door_idx: usize,
    },
    ProcessAtStation {
        task_idx: usize,
        door_idx: Option<usize>,
    },
    CloseDoor {
        task_idx: usize,
        door_idx: usize,
    },
}

#[derive(Clone, Debug)]
struct CookState {
    pos: Vec2,
    theta_rad: f64,
    speed_m_s: f64,
    phase: CookPhase,
    attached_rack: Option<usize>,
    waypoints: Vec<Vec2>,
    wp_index: usize,
    remaining_process_s: f64,
    yielding: bool,
    blocked_ticks: u32,
    retreat_ticks_remaining: u32,
    wait_hold_ticks: u32,
    best_wp_dist_m: f64,
    stall_ticks: u32,
    retreat_dir: Vec2,
    last_blocker: Option<String>,
    /// Whom this person passes side-on.
    passes: Vec<usize>,
    total_distance_m: f64,
    pivot_count: u64,
    total_yield_s: f64,
    lumbar_torque_nm: f64,
    last_completed_task: Option<usize>,
}

#[derive(Clone, Debug)]
struct RackState {
    pos: Vec2,
    theta_rad: f64,
    held_by: Option<usize>,
}

#[derive(Clone, Debug)]
struct DoorState {
    u: f64,
    owner_cook: Option<usize>,
    open_integral_s: f64,
    open_duration_s: f64,
    conflict_dwell_s: f64,
    infiltration_energy_j: f64,
    signed_enclosure_energy_j: f64,
    frost_fusion_energy_j: f64,
    last_infiltration_w: f64,
    opening_samples: Vec<(u64, f64)>,
}

#[derive(Clone, Debug)]
struct TaskTracker {
    started: bool,
    completed: bool,
    start_s: f64,
    finish_s: f64,
    finish_tick: u64,
    transit_s: f64,
    queue_wait_s: f64,
    aisle_yield_s: f64,
    door_conflict_s: f64,
    process_s: f64,
}

#[derive(Clone, Debug)]
struct OpenConflictKey {
    kind: ConflictEventKind,
    actor_id: String,
    blocker_id: String,
}

impl PartialEq for OpenConflictKey {
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind
            && self.actor_id == other.actor_id
            && self.blocker_id == other.blocker_id
    }
}

impl Eq for OpenConflictKey {}

/// Compute the physical `26"` sheet-pan extraction & door-apron clearance box
/// extending directly out from an appliance door aperture into the floor plane.
///
/// Uses purely the door's own physical geometry (`leaf_width_m`) and the standard
/// `26"` (`660.4 mm`) commercial sheet-pan length — zero corridor-width assumptions.
fn door_extraction_apron_obb(geom: &DoorGeometry) -> Obb2D {
    let closed_dir = Vec2::unit_from_angle(geom.closed_angle_rad);
    // Outward normal pointing into the swing sector at mid-opening.
    let mid_dir = Vec2::unit_from_angle(geom.angle_at(0.5));
    let raw_out = Vec2::new(-closed_dir.y, closed_dir.x);
    let outward = if raw_out.dot(mid_dir) >= 0.0 {
        raw_out
    } else {
        raw_out.scale(-1.0)
    };
    let apron_depth_m = SPEED_RACK_LENGTH_M; // 26" sheet pan extraction length
    let apron_span_m = geom.leaf_width_m + 0.70;
    let aperture_mid = geom.hinge.add(closed_dir.scale(0.5 * geom.leaf_width_m));
    let center = aperture_mid.add(outward.scale(0.5 * apron_depth_m));
    Obb2D::new(
        center,
        0.5 * apron_span_m,
        0.5 * apron_depth_m,
        geom.closed_angle_rad,
    )
}

/// Compute the cook's handle position behind a speed rack along `-unit(theta)`.
fn cook_pos_behind_rack(
    rack_pos: Vec2,
    rack_theta: f64,
    rack_half_length_m: f64,
    cook_radius_m: f64,
) -> Vec2 {
    let fwd = Vec2::unit_from_angle(rack_theta);
    rack_pos.sub(fwd.scale(rack_half_length_m + cook_radius_m + RACK_HANDLE_GAP_M))
}

/// Compute rack center ahead of a cook along `+unit(theta)`.
fn rack_pos_ahead_of_cook(
    cook_pos: Vec2,
    theta: f64,
    rack_half_length_m: f64,
    cook_radius_m: f64,
) -> Vec2 {
    let fwd = Vec2::unit_from_angle(theta);
    cook_pos.add(fwd.scale(rack_half_length_m + cook_radius_m + RACK_HANDLE_GAP_M))
}

// ===========================================================================
// Layout & Initial Collision Validation (Fail-Closed)
// ===========================================================================

fn validate_layout_and_config(
    layout: &KitchenLayout,
    config: SpatialSimConfig,
) -> Result<(HashMap<String, usize>, HashMap<String, usize>), KitchenFlowError> {
    validate_clean_wire_identifier("scenario_id", &layout.scenario_id)?;
    if !layout.room_width_m.is_finite() || layout.room_width_m <= 1.0 || layout.room_width_m > 120.0
    {
        return Err(KitchenFlowError::InvalidSpec {
            field: "room_width_m",
            detail: "room width must be finite in (1.0, 120.0] m".to_string(),
        });
    }
    if !layout.room_depth_m.is_finite() || layout.room_depth_m <= 1.0 || layout.room_depth_m > 120.0
    {
        return Err(KitchenFlowError::InvalidSpec {
            field: "room_depth_m",
            detail: "room depth must be finite in (1.0, 120.0] m".to_string(),
        });
    }
    if !layout.ceiling_height_m.is_finite()
        || layout.ceiling_height_m < 2.1
        || layout.ceiling_height_m > 15.0
    {
        return Err(KitchenFlowError::InvalidSpec {
            field: "ceiling_height_m",
            detail: "ceiling height must be finite in [2.1, 15.0] m".to_string(),
        });
    }
    if !layout.ambient_temp_k.is_finite() || !(250.0..=350.0).contains(&layout.ambient_temp_k) {
        return Err(KitchenFlowError::InvalidSpec {
            field: "ambient_temp_k",
            detail: "ambient temperature must be finite in [250, 350] K".to_string(),
        });
    }
    if !layout.ambient_rh.is_finite() || !(0.0..=1.0).contains(&layout.ambient_rh) {
        return Err(KitchenFlowError::InvalidSpec {
            field: "ambient_rh",
            detail: "ambient RH must be finite in [0, 1]".to_string(),
        });
    }
    if !layout.barometric_pressure_pa.is_finite()
        || !(50_000.0..=120_000.0).contains(&layout.barometric_pressure_pa)
    {
        return Err(KitchenFlowError::InvalidSpec {
            field: "barometric_pressure_pa",
            detail: "barometric pressure must be finite in [50_000, 120_000] Pa".to_string(),
        });
    }
    if !config.dt_s.is_finite() || !(0.05..=0.5).contains(&config.dt_s) {
        return Err(KitchenFlowError::InvalidSpec {
            field: "config.dt_s",
            detail: "dt_s must be finite in [0.05, 0.5] s".to_string(),
        });
    }
    if !config.max_duration_s.is_finite() || config.max_duration_s <= 0.0 {
        return Err(KitchenFlowError::InvalidSpec {
            field: "config.max_duration_s",
            detail: "max_duration_s must be finite and positive".to_string(),
        });
    }
    let total_ticks = (config.max_duration_s / config.dt_s).ceil() as u64;
    if total_ticks == 0 || total_ticks > MAX_SIM_TICKS {
        return Err(KitchenFlowError::InvalidSpec {
            field: "config.max_duration_s",
            detail: format!("tick count {total_ticks} outside admitted [1, {MAX_SIM_TICKS}]"),
        });
    }
    if !config.replay_sample_interval_s.is_finite() || config.replay_sample_interval_s < config.dt_s
    {
        return Err(KitchenFlowError::InvalidSpec {
            field: "config.replay_sample_interval_s",
            detail: "replay_sample_interval_s must be finite and >= dt_s".to_string(),
        });
    }
    if !config.heatmap_cell_size_m.is_finite() || !(0.2..=4.0).contains(&config.heatmap_cell_size_m)
    {
        return Err(KitchenFlowError::InvalidSpec {
            field: "config.heatmap_cell_size_m",
            detail: "heatmap_cell_size_m must be finite in [0.2, 4.0] m".to_string(),
        });
    }
    if !config.nav_grid_cell_m.is_finite() || !(0.05..=0.5).contains(&config.nav_grid_cell_m) {
        return Err(KitchenFlowError::InvalidSpec {
            field: "config.nav_grid_cell_m",
            detail: "nav_grid_cell_m must be finite in [0.05, 0.5] m".to_string(),
        });
    }
    if layout.cooks.is_empty() {
        return Err(KitchenFlowError::InvalidSpec {
            field: "cooks",
            detail: "at least one cook agent is required".to_string(),
        });
    }

    let mut fixture_map = HashMap::new();
    for (idx, fix) in layout.fixtures.iter().enumerate() {
        validate_clean_wire_identifier("fixture_id", &fix.fixture_id)?;
        validate_clean_wire_identifier("fixture.archetype_id", &fix.archetype_id)?;
        if !is_valid_generic_archetype_id(&fix.archetype_id) {
            return Err(KitchenFlowError::InvalidSpec {
                field: "fixture.archetype_id",
                detail: format!(
                    "archetype {:?} must match ^(NSF|ARCH)-[A-Z0-9-]+$",
                    fix.archetype_id
                ),
            });
        }
        if !fix.bounds.center.is_finite()
            || !fix.bounds.half_length_m.is_finite()
            || !fix.bounds.half_width_m.is_finite()
            || fix.bounds.half_length_m <= 0.0
            || fix.bounds.half_width_m <= 0.0
            || !fix.service_point.is_finite()
            || fix.capacity == 0
        {
            return Err(KitchenFlowError::InvalidSpec {
                field: "fixtures",
                detail: format!(
                    "fixture {:?} has invalid bounds or capacity",
                    fix.fixture_id
                ),
            });
        }
        let wall_pen = obb_vs_room_walls_penetration(
            fix.bounds,
            layout.room_width_m + 1.0e-6,
            layout.room_depth_m + 1.0e-6,
        );
        if wall_pen > 1.0e-3 {
            return Err(KitchenFlowError::InitialCollision {
                entity_a: fix.fixture_id.clone(),
                entity_b: "room_walls".to_string(),
                penetration_mm: wall_pen * 1000.0,
            });
        }
        if fixture_map.insert(fix.fixture_id.clone(), idx).is_some() {
            return Err(KitchenFlowError::InvalidSpec {
                field: "fixture_id",
                detail: format!("duplicate fixture_id {:?}", fix.fixture_id),
            });
        }
    }

    let mut door_map = HashMap::new();
    for (idx, door) in layout.doors.iter().enumerate() {
        validate_clean_wire_identifier("door_id", &door.door_id)?;
        if !fixture_map.contains_key(&door.fixture_id) {
            return Err(KitchenFlowError::InvalidSpec {
                field: "door.fixture_id",
                detail: format!(
                    "door {:?} references unknown fixture {:?}",
                    door.door_id, door.fixture_id
                ),
            });
        }
        let g = &door.geometry;
        if !g.hinge.is_finite()
            || g.hinge.x < -1.0e-6
            || g.hinge.x > layout.room_width_m + 1.0e-6
            || g.hinge.y < -1.0e-6
            || g.hinge.y > layout.room_depth_m + 1.0e-6
            || !g.leaf_width_m.is_finite()
            || g.leaf_width_m <= 0.05
            || !g.leaf_thickness_m.is_finite()
            || g.leaf_thickness_m <= 0.005
            || !g.opening_height_m.is_finite()
            || g.opening_height_m <= 0.1
            || !g.max_swing_rad.is_finite()
            || g.max_swing_rad <= 0.0
            || !door.enclosure_temp_k.is_finite()
            || !(180.0..=600.0).contains(&door.enclosure_temp_k)
            || !door.enclosure_rh.is_finite()
            || !(0.0..=1.0).contains(&door.enclosure_rh)
            || !door.discharge_coefficient.is_finite()
            || door.discharge_coefficient <= 0.0
            || door.discharge_coefficient > 1.0
            || !door.curtain_transmission.is_finite()
            || !(0.0..=1.0).contains(&door.curtain_transmission)
            || !door.open_slew_rate_per_s.is_finite()
            || door.open_slew_rate_per_s <= 0.0
            || !door.close_slew_rate_per_s.is_finite()
            || door.close_slew_rate_per_s <= 0.0
            || door.enclosure_rh * saturation_vapor_pressure_pa(door.enclosure_temp_k)
                >= 0.99 * layout.barometric_pressure_pa
        {
            return Err(KitchenFlowError::InvalidSpec {
                field: "doors",
                detail: format!(
                    "door {:?} has invalid geometry or thermal spec",
                    door.door_id
                ),
            });
        }
        if door_map.insert(door.door_id.clone(), idx).is_some() {
            return Err(KitchenFlowError::InvalidSpec {
                field: "door_id",
                detail: format!("duplicate door_id {:?}", door.door_id),
            });
        }
    }

    for (i, cook) in layout.cooks.iter().enumerate() {
        validate_clean_wire_identifier("cook_id", &cook.cook_id)?;
        validate_clean_wire_identifier("cook.role", &cook.role)?;
        if !cook.start_pos.is_finite()
            || !cook.radius_m.is_finite()
            || !(0.15..=0.40).contains(&cook.radius_m)
            || !cook.max_speed_m_s.is_finite()
            || !(0.2..=3.0).contains(&cook.max_speed_m_s)
            || !cook.max_turn_rate_rad_s.is_finite()
            || cook.max_turn_rate_rad_s <= 0.0
            || !cook.push_force_n.is_finite()
            || cook.push_force_n <= 0.0
        {
            return Err(KitchenFlowError::InvalidSpec {
                field: "cooks",
                detail: format!("cook {:?} has invalid kinematics", cook.cook_id),
            });
        }
        let wp = circle_vs_room_walls_penetration(
            cook.start_pos,
            cook.radius_m,
            layout.room_width_m,
            layout.room_depth_m,
        );
        if wp > 1.0e-6 {
            return Err(KitchenFlowError::InitialCollision {
                entity_a: cook.cook_id.clone(),
                entity_b: "room_walls".to_string(),
                penetration_mm: wp * 1000.0,
            });
        }
        for fix in &layout.fixtures {
            let fp = circle_vs_obb_penetration(cook.start_pos, cook.radius_m, fix.bounds);
            if fp > 1.0e-6 {
                return Err(KitchenFlowError::InitialCollision {
                    entity_a: cook.cook_id.clone(),
                    entity_b: fix.fixture_id.clone(),
                    penetration_mm: fp * 1000.0,
                });
            }
        }
        for other in layout.cooks.iter().skip(i + 1) {
            let cp = circle_vs_circle_penetration(
                cook.start_pos,
                cook.radius_m,
                other.start_pos,
                other.radius_m,
            );
            if cp > 1.0e-6 {
                return Err(KitchenFlowError::InitialCollision {
                    entity_a: cook.cook_id.clone(),
                    entity_b: other.cook_id.clone(),
                    penetration_mm: cp * 1000.0,
                });
            }
        }
    }

    for (i, rack) in layout.racks.iter().enumerate() {
        validate_clean_wire_identifier("rack_id", &rack.rack_id)?;
        validate_clean_wire_identifier("rack.archetype_id", &rack.archetype_id)?;
        if !is_valid_generic_archetype_id(&rack.archetype_id) {
            return Err(KitchenFlowError::InvalidSpec {
                field: "rack.archetype_id",
                detail: format!("rack archetype {:?} invalid", rack.archetype_id),
            });
        }
        if !rack.start_pos.is_finite()
            || !rack.width_m.is_finite()
            || rack.width_m <= 0.1
            || !rack.length_m.is_finite()
            || rack.length_m <= 0.1
            || !rack.min_turn_radius_m.is_finite()
            || rack.min_turn_radius_m < 0.30
            || !rack.tare_mass_kg.is_finite()
            || rack.tare_mass_kg <= 0.0
            || !rack.mass_per_pan_kg.is_finite()
            || rack.mass_per_pan_kg < 0.0
            || !rack.rolling_friction_coeff.is_finite()
            || !(0.0..=0.25).contains(&rack.rolling_friction_coeff)
        {
            return Err(KitchenFlowError::InvalidSpec {
                field: "racks",
                detail: format!("rack {:?} has invalid physical parameters", rack.rack_id),
            });
        }
        let obb = rack.obb_at(rack.start_pos, rack.start_theta_rad);
        let wp = obb_vs_room_walls_penetration(obb, layout.room_width_m, layout.room_depth_m);
        if wp > 1.0e-6 {
            return Err(KitchenFlowError::InitialCollision {
                entity_a: rack.rack_id.clone(),
                entity_b: "room_walls".to_string(),
                penetration_mm: wp * 1000.0,
            });
        }
        for fix in &layout.fixtures {
            let fp = obb_vs_obb_penetration(obb, fix.bounds);
            if fp > 1.0e-6 {
                return Err(KitchenFlowError::InitialCollision {
                    entity_a: rack.rack_id.clone(),
                    entity_b: fix.fixture_id.clone(),
                    penetration_mm: fp * 1000.0,
                });
            }
        }
        for cook in &layout.cooks {
            let cp = circle_vs_obb_penetration(cook.start_pos, cook.radius_m, obb);
            if cp > 1.0e-6 {
                return Err(KitchenFlowError::InitialCollision {
                    entity_a: rack.rack_id.clone(),
                    entity_b: cook.cook_id.clone(),
                    penetration_mm: cp * 1000.0,
                });
            }
        }
        for other in layout.racks.iter().skip(i + 1) {
            let other_obb = other.obb_at(other.start_pos, other.start_theta_rad);
            let rp = obb_vs_obb_penetration(obb, other_obb);
            if rp > 1.0e-6 {
                return Err(KitchenFlowError::InitialCollision {
                    entity_a: rack.rack_id.clone(),
                    entity_b: other.rack_id.clone(),
                    penetration_mm: rp * 1000.0,
                });
            }
        }
    }

    // Validate task DAG structure and verify acyclicity via max-plus analyzer upfront!
    let mut base_latencies = Vec::with_capacity(layout.tasks.len());
    let mut base_releases = Vec::with_capacity(layout.tasks.len());
    let mut base_edges = Vec::new();
    for (idx, task) in layout.tasks.iter().enumerate() {
        validate_clean_wire_identifier("task_id", &task.task_id)?;
        validate_clean_wire_identifier("dish_id", &task.dish_id)?;
        if task.assigned_cook >= layout.cooks.len() {
            return Err(KitchenFlowError::InvalidSpec {
                field: "task.assigned_cook",
                detail: format!("task {:?} assigned_cook out of range", task.task_id),
            });
        }
        if !fixture_map.contains_key(&task.station_fixture_id) {
            return Err(KitchenFlowError::InvalidSpec {
                field: "task.station_fixture_id",
                detail: format!(
                    "task {:?} references unknown fixture {:?}",
                    task.task_id, task.station_fixture_id
                ),
            });
        }
        if let Some(did) = &task.door_id {
            if !door_map.contains_key(did) {
                return Err(KitchenFlowError::InvalidSpec {
                    field: "task.door_id",
                    detail: format!("task {:?} references unknown door {did:?}", task.task_id),
                });
            }
            if !task.door_open_fraction.is_finite()
                || !(0.0..=1.0).contains(&task.door_open_fraction)
            {
                return Err(KitchenFlowError::InvalidSpec {
                    field: "task.door_open_fraction",
                    detail: format!("task {:?} door_open_fraction outside [0, 1]", task.task_id),
                });
            }
        }
        if let Some(rid) = task.rack_id {
            if rid >= layout.racks.len() {
                return Err(KitchenFlowError::InvalidSpec {
                    field: "task.rack_id",
                    detail: format!("task {:?} rack_id out of range", task.task_id),
                });
            }
        }
        if !task.process_duration_s.is_finite()
            || task.process_duration_s < 0.0
            || !task.unattended_s.is_finite()
            || task.unattended_s < 0.0
            || !task.release_time_s.is_finite()
            || task.release_time_s < 0.0
            || !task.carrying_mass_kg.is_finite()
            || task.carrying_mass_kg < 0.0
            || !task.work_height_m.is_finite()
            || !(0.1..=2.3).contains(&task.work_height_m)
        {
            return Err(KitchenFlowError::InvalidSpec {
                field: "tasks",
                detail: format!("task {:?} has invalid numeric timing or load", task.task_id),
            });
        }
        base_latencies.push(task.process_duration_s);
        base_releases.push(task.release_time_s);
        for &p in &task.predecessors {
            base_edges.push((p, idx));
        }
    }
    let mut precheck_dag = TropicalTaskDag::with_release_times(base_latencies, base_releases);
    for (u, v) in base_edges {
        precheck_dag.add_edge(u, v);
    }
    let _ = precheck_dag.critical_path()?;

    Ok((fixture_map, door_map))
}

// ===========================================================================
// Continuous Swept Collision Evaluation for Candidate Moves
// ===========================================================================

#[allow(clippy::too_many_arguments)]
fn check_candidate_move(
    cook_idx: usize,
    c0: Vec2,
    c1: Vec2,
    rack_move: Option<(usize, Obb2D, Obb2D)>,
    layout: &KitchenLayout,
    cooks: &[CookState],
    racks: &[RackState],
    doors: &[DoorState],
    extra_clearance_m: f64,
) -> Option<String> {
    check_candidate_move_detailed(
        cook_idx,
        c0,
        c1,
        rack_move,
        layout,
        cooks,
        racks,
        doors,
        extra_clearance_m,
        false,
    )
    .map(|(id, _)| id)
}

/// How close the middles of two people may come [m]: side-on while one passes the other.
fn people_reach_m(a: usize, b: usize, layout: &KitchenLayout, cooks: &[CookState]) -> f64 {
    if cooks[a].passes.contains(&b) || cooks[b].passes.contains(&a) {
        SIDE_ON_M
    } else {
        layout.cooks[a].radius_m + layout.cooks[b].radius_m
    }
}

/// The person beside whom somebody walks side-on.
fn side_on_beside(c_idx: usize, layout: &KitchenLayout, cooks: &[CookState]) -> Option<usize> {
    cooks[c_idx].passes.iter().copied().find(|&other| {
        let square_m = layout.cooks[c_idx].radius_m + layout.cooks[other].radius_m;
        cooks[c_idx].pos.distance_to(cooks[other].pos) < square_m
    })
}

/// Let somebody whom a person ahead holds up turn side-on and pass them. Nobody does with a rack.
fn pass_side_on(
    c_idx: usize,
    travel_u: Vec2,
    final_goal: Vec2,
    layout: &KitchenLayout,
    cooks: &mut [CookState],
    nav: &NavGrid,
) -> bool {
    let (me, radius_m) = (&cooks[c_idx], layout.cooks[c_idx].radius_m);
    if me.attached_rack.is_some() {
        return false;
    }
    let ahead = |other: &CookState| other.pos.sub(me.pos).dot(travel_u) > 0.0;
    let Some((away_m, other)) = cooks
        .iter()
        .enumerate()
        .filter(|&(j, other)| j != c_idx && !me.passes.contains(&j) && ahead(other))
        .map(|(j, other)| (other.pos.distance_to(me.pos), j))
        .min_by(|a, b| a.0.total_cmp(&b.0))
    else {
        return false;
    };
    if away_m > PASSES_WITHIN_M || cooks[other].attached_rack.is_some() {
        return false;
    }
    let clearance_m = radius_m + 0.005;
    let bodies: Vec<(Vec2, f64)> = me
        .passes
        .iter()
        .chain([&other])
        .map(|&j| (cooks[j].pos, SIDE_ON_M + 0.02 - clearance_m))
        .collect();
    let waypoints = nav.plan_waypoints(me.pos, final_goal, false, clearance_m, layout, &bodies);
    let me = &mut cooks[c_idx];
    me.waypoints = waypoints;
    me.wp_index = 0;
    me.passes.push(other);
    me.blocked_ticks = 0;
    me.stall_ticks = 0;
    me.best_wp_dist_m = f64::INFINITY;
    true
}

#[allow(clippy::too_many_arguments)]
fn check_candidate_move_detailed(
    cook_idx: usize,
    c0: Vec2,
    c1: Vec2,
    rack_move: Option<(usize, Obb2D, Obb2D)>,
    layout: &KitchenLayout,
    cooks: &[CookState],
    racks: &[RackState],
    doors: &[DoorState],
    extra_clearance_m: f64,
    avoid_door_aprons: bool,
) -> Option<(String, Option<Vec2>)> {
    let cook_r = layout.cooks[cook_idx].radius_m + extra_clearance_m;
    if circle_vs_room_walls_penetration(c1, cook_r, layout.room_width_m, layout.room_depth_m) > 0.0
    {
        return Some(("room_walls".to_string(), None));
    }
    if let Some((_, _, r1)) = rack_move {
        let mut padded = r1;
        padded.half_length_m += extra_clearance_m;
        padded.half_width_m += extra_clearance_m;
        if obb_vs_room_walls_penetration(padded, layout.room_width_m, layout.room_depth_m) > 0.0 {
            return Some(("room_walls".to_string(), None));
        }
    }

    for fix in &layout.fixtures {
        if swept_circle_vs_obb_penetration(c0, c1, cook_r, fix.bounds) > 0.0 {
            return Some((fix.fixture_id.clone(), Some(fix.bounds.center)));
        }
        if let Some((_, r0, r1)) = rack_move {
            let mut r0p = r0;
            let mut r1p = r1;
            r0p.half_length_m += extra_clearance_m;
            r0p.half_width_m += extra_clearance_m;
            r1p.half_length_m += extra_clearance_m;
            r1p.half_width_m += extra_clearance_m;
            if swept_obb_vs_obb_penetration(r0p, r1p, fix.bounds) > 0.0 {
                return Some((fix.fixture_id.clone(), Some(fix.bounds.center)));
            }
        }
    }

    for (j, other) in cooks.iter().enumerate() {
        if j == cook_idx {
            continue;
        }
        let or = layout.cooks[j].radius_m;
        let beside = people_reach_m(cook_idx, j, layout, cooks) - or + extra_clearance_m;
        if swept_circle_vs_circle_penetration(c0, c1, beside, other.pos, or) > 0.0 {
            return Some((layout.cooks[j].cook_id.clone(), Some(other.pos)));
        }
        if let Some((_, r0, r1)) = rack_move {
            if swept_obb_vs_circle_penetration(r0, r1, other.pos, or + extra_clearance_m) > 0.0 {
                return Some((layout.cooks[j].cook_id.clone(), Some(other.pos)));
            }
        }
    }

    let own_rack = rack_move.map(|(idx, _, _)| idx);
    for (r_idx, rack) in racks.iter().enumerate() {
        if Some(r_idx) == own_rack {
            continue;
        }
        let robb = layout.racks[r_idx].obb_at(rack.pos, rack.theta_rad);
        if swept_circle_vs_obb_penetration(c0, c1, cook_r, robb) > 0.0 {
            return Some((layout.racks[r_idx].rack_id.clone(), Some(robb.center)));
        }
        if let Some((_, r0, r1)) = rack_move {
            let mut r0p = r0;
            let mut r1p = r1;
            r0p.half_length_m += extra_clearance_m;
            r0p.half_width_m += extra_clearance_m;
            r1p.half_length_m += extra_clearance_m;
            r1p.half_width_m += extra_clearance_m;
            if swept_obb_vs_obb_penetration(r0p, r1p, robb) > 0.0 {
                return Some((layout.racks[r_idx].rack_id.clone(), Some(robb.center)));
            }
        }
    }

    for (d_idx, door) in doors.iter().enumerate() {
        if door.u <= 1.0e-3 {
            continue;
        }
        let panel = layout.doors[d_idx].geometry.panel_obb_at(door.u);
        if swept_circle_vs_obb_penetration(c0, c1, cook_r, panel) > 0.0 {
            return Some((layout.doors[d_idx].door_id.clone(), Some(panel.center)));
        }
        if let Some((_, r0, r1)) = rack_move {
            let mut r0p = r0;
            let mut r1p = r1;
            r0p.half_length_m += extra_clearance_m;
            r0p.half_width_m += extra_clearance_m;
            r1p.half_length_m += extra_clearance_m;
            r1p.half_width_m += extra_clearance_m;
            if swept_obb_vs_obb_penetration(r0p, r1p, panel) > 0.0 {
                return Some((layout.doors[d_idx].door_id.clone(), Some(panel.center)));
            }
        }
        if avoid_door_aprons && door.owner_cook != Some(cook_idx) {
            let apron = door_extraction_apron_obb(&layout.doors[d_idx].geometry);
            if swept_circle_vs_obb_penetration(c0, c1, cook_r, apron) > 0.0 {
                return Some((layout.doors[d_idx].door_id.clone(), Some(apron.center)));
            }
            if let Some((_, r0, r1)) = rack_move {
                if swept_obb_vs_obb_penetration(r0, r1, apron) > 0.0 {
                    return Some((layout.doors[d_idx].door_id.clone(), Some(apron.center)));
                }
            }
        }
    }

    None
}

fn check_door_sweep_blocker(
    door_idx: usize,
    u0: f64,
    u1: f64,
    layout: &KitchenLayout,
    cooks: &[CookState],
    racks: &[RackState],
) -> Option<String> {
    let geom = &layout.doors[door_idx].geometry;
    for (c_idx, cook) in cooks.iter().enumerate() {
        let pen =
            geom.circle_vs_swept_arc_penetration(cook.pos, layout.cooks[c_idx].radius_m, u0, u1);
        if pen > 0.0 {
            return Some(layout.cooks[c_idx].cook_id.clone());
        }
    }
    for (r_idx, rack) in racks.iter().enumerate() {
        let robb = layout.racks[r_idx].obb_at(rack.pos, rack.theta_rad);
        if geom.obb_vs_swept_arc_penetration(robb, u0, u1) > 0.0 {
            return Some(layout.racks[r_idx].rack_id.clone());
        }
    }
    None
}

fn check_door_apron_intruder(
    door_idx: usize,
    owner_cook: usize,
    owner_rack: Option<usize>,
    layout: &KitchenLayout,
    cooks: &[CookState],
    racks: &[RackState],
) -> Option<String> {
    let apron = door_extraction_apron_obb(&layout.doors[door_idx].geometry);
    for (c_idx, cook) in cooks.iter().enumerate() {
        if c_idx == owner_cook {
            continue;
        }
        if circle_vs_obb_penetration(cook.pos, layout.cooks[c_idx].radius_m, apron) > 0.0 {
            return Some(layout.cooks[c_idx].cook_id.clone());
        }
    }
    for (r_idx, rack) in racks.iter().enumerate() {
        if Some(r_idx) == owner_rack {
            continue;
        }
        let robb = layout.racks[r_idx].obb_at(rack.pos, rack.theta_rad);
        if obb_vs_obb_penetration(robb, apron) > 0.0 {
            return Some(layout.racks[r_idx].rack_id.clone());
        }
    }
    None
}

/// Independent frame-end exact pairwise penetration audit using `fs-contact` broad phase.
fn audit_frame_penetration_mm(
    layout: &KitchenLayout,
    cooks: &[CookState],
    racks: &[RackState],
    doors: &[DoorState],
    cancel: &CancelGate,
) -> Result<(f64, u64, u64), KitchenFlowError> {
    let mut items: Vec<SweepItem> =
        Vec::with_capacity(cooks.len() + racks.len() + doors.len() + layout.fixtures.len());
    for (i, c) in cooks.iter().enumerate() {
        items.push(
            make_broad_phase_item(
                BP_COOK_BASE + i as u64,
                c.pos,
                c.pos,
                layout.cooks[i].radius_m,
                BROAD_PHASE_PADDING_M,
            )
            .map_err(|e| KitchenFlowError::BroadPhase {
                detail: e.to_string(),
            })?,
        );
    }
    for (i, r) in racks.iter().enumerate() {
        let obb = layout.racks[i].obb_at(r.pos, r.theta_rad);
        items.push(
            make_broad_phase_item(
                BP_RACK_BASE + i as u64,
                r.pos,
                r.pos,
                obb.circumradius(),
                BROAD_PHASE_PADDING_M,
            )
            .map_err(|e| KitchenFlowError::BroadPhase {
                detail: e.to_string(),
            })?,
        );
    }
    for (i, d) in doors.iter().enumerate() {
        if d.u > 1.0e-3 {
            let panel = layout.doors[i].geometry.panel_obb_at(d.u);
            items.push(
                make_broad_phase_item(
                    BP_DOOR_BASE + i as u64,
                    panel.center,
                    panel.center,
                    panel.circumradius(),
                    BROAD_PHASE_PADDING_M,
                )
                .map_err(|e| KitchenFlowError::BroadPhase {
                    detail: e.to_string(),
                })?,
            );
        }
    }
    for (i, f) in layout.fixtures.iter().enumerate() {
        items.push(
            make_broad_phase_item(
                BP_FIXTURE_BASE + i as u64,
                f.bounds.center,
                f.bounds.center,
                f.bounds.circumradius(),
                BROAD_PHASE_PADDING_M,
            )
            .map_err(|e| KitchenFlowError::BroadPhase {
                detail: e.to_string(),
            })?,
        );
    }

    let report = run_kitchen_broad_phase(&items, || cancel.is_requested()).map_err(|e| {
        if cancel.is_requested() {
            KitchenFlowError::Cancelled
        } else {
            KitchenFlowError::BroadPhase {
                detail: e.to_string(),
            }
        }
    })?;

    let mut max_pen_m = 0.0_f64;

    // Room wall boundary checks.
    for (i, c) in cooks.iter().enumerate() {
        max_pen_m = max_pen_m.max(circle_vs_room_walls_penetration(
            c.pos,
            layout.cooks[i].radius_m,
            layout.room_width_m,
            layout.room_depth_m,
        ));
    }
    for (i, r) in racks.iter().enumerate() {
        let obb = layout.racks[i].obb_at(r.pos, r.theta_rad);
        max_pen_m = max_pen_m.max(obb_vs_room_walls_penetration(
            obb,
            layout.room_width_m,
            layout.room_depth_m,
        ));
    }

    // Exact narrow-phase evaluation on every overlapping broad-phase pair.
    for pair in &report.pairs {
        let pen = evaluate_pair_penetration(pair.id_a, pair.id_b, layout, cooks, racks, doors);
        if pen > max_pen_m {
            max_pen_m = pen;
        }
    }

    Ok((
        max_pen_m * 1000.0,
        report.pruned_pairs as u64,
        report.checked_pairs as u64,
    ))
}

fn evaluate_pair_penetration(
    id_a: u64,
    id_b: u64,
    layout: &KitchenLayout,
    cooks: &[CookState],
    racks: &[RackState],
    doors: &[DoorState],
) -> f64 {
    enum Shape {
        Circle(Vec2, f64),
        Box(Obb2D),
        Fixture(Obb2D),
        Door(Obb2D),
    }
    let to_shape = |id: u64| -> Shape {
        if id < BP_RACK_BASE {
            let i = (id - BP_COOK_BASE) as usize;
            Shape::Circle(cooks[i].pos, layout.cooks[i].radius_m)
        } else if id < BP_DOOR_BASE {
            let i = (id - BP_RACK_BASE) as usize;
            Shape::Box(layout.racks[i].obb_at(racks[i].pos, racks[i].theta_rad))
        } else if id < BP_FIXTURE_BASE {
            let i = (id - BP_DOOR_BASE) as usize;
            Shape::Door(layout.doors[i].geometry.panel_obb_at(doors[i].u))
        } else {
            let i = (id - BP_FIXTURE_BASE) as usize;
            Shape::Fixture(layout.fixtures[i].bounds)
        }
    };
    match (to_shape(id_a), to_shape(id_b)) {
        (Shape::Circle(c1, _), Shape::Circle(c2, r2)) => {
            let person = |id: u64| (id - BP_COOK_BASE) as usize;
            let reach = people_reach_m(person(id_a), person(id_b), layout, cooks);
            circle_vs_circle_penetration(c1, reach - r2, c2, r2)
        }
        (Shape::Circle(c, r), Shape::Box(b) | Shape::Fixture(b) | Shape::Door(b))
        | (Shape::Box(b) | Shape::Fixture(b) | Shape::Door(b), Shape::Circle(c, r)) => {
            circle_vs_obb_penetration(c, r, b)
        }
        (Shape::Box(a), Shape::Box(b) | Shape::Fixture(b) | Shape::Door(b))
        | (Shape::Fixture(b) | Shape::Door(b), Shape::Box(a)) => obb_vs_obb_penetration(a, b),
        // Static fixture vs fixture or door hinge flush against its own parent fixture.
        _ => 0.0,
    }
}

// ===========================================================================
// Main Continuous Multi-Agent Spatial-Contact Simulation Loop
// ===========================================================================

/// Run the deterministic multi-agent crew, `20.5" x 26"` speed-rack, and dynamic
/// door-swing spatial-contact flow simulation.
///
/// Enforces:
/// - Zero hardcoded `yield_sec` formula and zero aisle-width lookups;
/// - Exact continuous swept collision + `fs-contact` broad-phase zero-penetration
///   (`max_penetration_mm < 1.0`) across every frame;
/// - Bidirectional `KM4.2` Gosney–Olama doorway infiltration coupling from realized
///   `u(t)` trajectories;
/// - Max-plus tropical critical-path makespan & bottleneck certification;
/// - Byte-free `fldt.catering.sim_replay.v1` + Pass-P9 numeric contour generation;
/// - Cooperative cancellation via [`CancelGate`].
#[allow(clippy::too_many_lines)]
pub fn simulate_kitchen_spatial(
    layout: &KitchenLayout,
    config: SpatialSimConfig,
    cancel: &CancelGate,
) -> Result<KitchenSpatialOutcome, KitchenFlowError> {
    if cancel.is_requested() {
        return Err(KitchenFlowError::Cancelled);
    }

    let (fixture_map, door_map) = validate_layout_and_config(layout, config)?;
    let nav = NavGrid::build(layout, config.nav_grid_cell_m)?;
    nav.check_every_way(layout)?;

    let dt = config.dt_s;
    let dt_ms = (dt * 1000.0).round() as u64;
    let sample_interval_ms = (config.replay_sample_interval_s * 1000.0).round() as u64;
    let sample_stride_ticks = ((config.replay_sample_interval_s / dt).round() as u64).max(1);
    let max_ticks = (config.max_duration_s / dt).ceil() as u64;

    let mut cooks: Vec<CookState> = layout
        .cooks
        .iter()
        .map(|c| CookState {
            pos: c.start_pos,
            theta_rad: wrap_angle_rad(c.start_theta_rad),
            speed_m_s: 0.0,
            phase: CookPhase::Idle,
            attached_rack: None,
            waypoints: Vec::new(),
            wp_index: 0,
            remaining_process_s: 0.0,
            yielding: false,
            blocked_ticks: 0,
            retreat_ticks_remaining: 0,
            wait_hold_ticks: 0,
            best_wp_dist_m: f64::INFINITY,
            stall_ticks: 0,
            retreat_dir: Vec2::ZERO,
            last_blocker: None,
            passes: Vec::new(),
            total_distance_m: 0.0,
            pivot_count: 0,
            total_yield_s: 0.0,
            lumbar_torque_nm: estimate_lumbar_torque_nm(
                c.height_m,
                c.torso_lever_arm_m,
                0.0,
                0.62 * c.height_m,
                0.0,
            ),
            last_completed_task: None,
        })
        .collect();

    let mut racks: Vec<RackState> = layout
        .racks
        .iter()
        .map(|r| RackState {
            pos: r.start_pos,
            theta_rad: wrap_angle_rad(r.start_theta_rad),
            held_by: None,
        })
        .collect();

    let mut doors: Vec<DoorState> = layout
        .doors
        .iter()
        .map(|_| DoorState {
            u: 0.0,
            owner_cook: None,
            open_integral_s: 0.0,
            open_duration_s: 0.0,
            conflict_dwell_s: 0.0,
            infiltration_energy_j: 0.0,
            signed_enclosure_energy_j: 0.0,
            frost_fusion_energy_j: 0.0,
            last_infiltration_w: 0.0,
            opening_samples: Vec::new(),
        })
        .collect();

    let mut trackers: Vec<TaskTracker> = layout
        .tasks
        .iter()
        .map(|_| TaskTracker {
            started: false,
            completed: false,
            start_s: 0.0,
            finish_s: 0.0,
            finish_tick: 0,
            transit_s: 0.0,
            queue_wait_s: 0.0,
            aisle_yield_s: 0.0,
            door_conflict_s: 0.0,
            process_s: 0.0,
        })
        .collect();

    // Realized serialization edges (same cook, same station, same rack) for tropical DAG.
    let mut realized_extra_edges: Vec<(usize, usize)> = Vec::new();
    let mut last_station_task: Vec<Option<usize>> = vec![None; layout.fixtures.len()];
    let mut last_rack_task: Vec<Option<usize>> = vec![None; layout.racks.len()];
    let mut station_occupied_s = vec![0.0_f64; layout.fixtures.len()];
    let mut station_peak_occ = vec![0usize; layout.fixtures.len()];
    let mut station_samples: Vec<Vec<(u64, u16)>> = vec![Vec::new(); layout.fixtures.len()];

    // Congestion heatmap grid (Pass P9).
    let hm_cell = config.heatmap_cell_size_m;
    let hm_nx = ((layout.room_width_m / hm_cell).ceil() as usize).max(1);
    let hm_ny = ((layout.room_depth_m / hm_cell).ceil() as usize).max(1);
    let hm_cell_area = hm_cell * hm_cell;
    let mut hm_agent_s = vec![0.0_f64; hm_nx * hm_ny];
    let mut hm_conflicts = vec![0u32; hm_nx * hm_ny];

    // Active contiguous conflict episode deduplication so logs are concise and accurate.
    let mut active_conflicts: Vec<(OpenConflictKey, usize)> = Vec::new();
    let mut conflict_events: Vec<SpatialConflictEvent> = Vec::new();
    let mut frames: Vec<ReplayFrameV1> = Vec::new();

    let mut max_penetration_mm = 0.0_f64;
    let mut peak_lumbar_nm = 0.0_f64;
    let mut sum_lumbar_nm = 0.0_f64;
    let mut lumbar_samples = 0u64;
    let mut total_bp_pruned = 0u64;
    let mut total_bp_checked = 0u64;
    let mut executed_ticks = 0u64;

    // Precompute station occupancy helper per tick.
    let mut tick: u64 = 0;
    while tick <= max_ticks {
        if tick & 63 == 0 && cancel.is_requested() {
            return Err(KitchenFlowError::Cancelled);
        }
        let t_s = tick as f64 * dt;
        let t_ms = tick * dt_ms;

        // 1. Dispatch ready tasks to idle cooks in deterministic task order.
        for c_idx in 0..cooks.len() {
            if cooks[c_idx].phase != CookPhase::Idle {
                continue;
            }
            let next_task = layout.tasks.iter().enumerate().find(|&(t_idx, task)| {
                !trackers[t_idx].started
                    && task.assigned_cook == c_idx
                    && t_s >= task.release_time_s - 1.0e-9
                    && task.predecessors.iter().all(|&p| {
                        let rest_s = layout.tasks[p].unattended_s;
                        trackers[p].completed
                            && (rest_s == 0.0 || t_s >= trackers[p].finish_s + rest_s - 1.0e-9)
                    })
                    && task.rack_id.is_none_or(|r| {
                        racks[r].held_by.is_none() || racks[r].held_by == Some(c_idx)
                    })
            });
            if let Some((t_idx, task)) = next_task {
                // Detach previously held rack if not needed by the new task.
                if let Some(prev_r) = cooks[c_idx].attached_rack {
                    if task.rack_id != Some(prev_r) {
                        racks[prev_r].held_by = None;
                        cooks[c_idx].attached_rack = None;
                    }
                }
                if let Some(prev_t) = cooks[c_idx].last_completed_task {
                    realized_extra_edges.push((prev_t, t_idx));
                }
                if let Some(r_idx) = task.rack_id {
                    if let Some(prev_rt) = last_rack_task[r_idx] {
                        if prev_rt != t_idx {
                            realized_extra_edges.push((prev_rt, t_idx));
                        }
                    }
                }
                trackers[t_idx].started = true;
                trackers[t_idx].start_s = t_s;
                cooks[c_idx].remaining_process_s = task.process_duration_s;
                cooks[c_idx].blocked_ticks = 0;
                cooks[c_idx].retreat_ticks_remaining = 0;
                cooks[c_idx].wait_hold_ticks = 0;
                cooks[c_idx].best_wp_dist_m = f64::INFINITY;
                cooks[c_idx].stall_ticks = 0;

                if let Some(r_idx) = task.rack_id {
                    if cooks[c_idx].attached_rack == Some(r_idx) {
                        let fix = &layout.fixtures[fixture_map[&task.station_fixture_id]];
                        let clear_r = 0.5 * layout.racks[r_idx].width_m + 0.005;
                        cooks[c_idx].waypoints = nav.plan_waypoints(
                            racks[r_idx].pos,
                            fix.service_point,
                            true,
                            clear_r,
                            layout,
                            &[],
                        );
                        cooks[c_idx].wp_index = 0;
                        cooks[c_idx].phase = CookPhase::TransitToStation { task_idx: t_idx };
                    } else {
                        let handle_pos = cook_pos_behind_rack(
                            racks[r_idx].pos,
                            racks[r_idx].theta_rad,
                            0.5 * layout.racks[r_idx].length_m,
                            layout.cooks[c_idx].radius_m,
                        );
                        let target = if check_candidate_move(
                            c_idx, handle_pos, handle_pos, None, layout, &cooks, &racks, &doors,
                            0.0,
                        )
                        .is_none()
                        {
                            handle_pos
                        } else {
                            // Try opposite symmetric handle end of the 20.5" x 26" speed rack.
                            cook_pos_behind_rack(
                                racks[r_idx].pos,
                                wrap_angle_rad(racks[r_idx].theta_rad + core::f64::consts::PI),
                                0.5 * layout.racks[r_idx].length_m,
                                layout.cooks[c_idx].radius_m,
                            )
                        };
                        cooks[c_idx].waypoints = nav.plan_waypoints(
                            cooks[c_idx].pos,
                            target,
                            false,
                            layout.cooks[c_idx].radius_m + 0.005,
                            layout,
                            &[],
                        );
                        cooks[c_idx].wp_index = 0;
                        cooks[c_idx].phase = CookPhase::FetchRack {
                            task_idx: t_idx,
                            rack_idx: r_idx,
                        };
                    }
                } else {
                    let fix = &layout.fixtures[fixture_map[&task.station_fixture_id]];
                    cooks[c_idx].waypoints = nav.plan_waypoints(
                        cooks[c_idx].pos,
                        fix.service_point,
                        false,
                        layout.cooks[c_idx].radius_m + 0.005,
                        layout,
                        &[],
                    );
                    cooks[c_idx].wp_index = 0;
                    cooks[c_idx].phase = CookPhase::TransitToStation { task_idx: t_idx };
                }
            }
        }

        // Track conflicts raised on this exact tick.
        let mut tick_conflicts: Vec<(OpenConflictKey, Vec2)> = Vec::new();

        // 2. Deterministic priority order for continuous steering & doorway operations.
        let mut priority_order: Vec<usize> = (0..cooks.len()).collect();
        priority_order.sort_by(|&a, &b| {
            let score = |idx: usize| -> i32 {
                let mut s = 0i32;
                if matches!(
                    cooks[idx].phase,
                    CookPhase::OpenDoor { .. }
                        | CookPhase::ProcessAtStation {
                            door_idx: Some(_),
                            ..
                        }
                        | CookPhase::CloseDoor { .. }
                ) {
                    s += 40;
                }
                if !matches!(cooks[idx].phase, CookPhase::Idle)
                    && cooks[idx].attached_rack.is_some()
                {
                    s += 20;
                }
                if let Some(t_idx) = active_task_of(cooks[idx].phase) {
                    s += i32::from(layout.tasks[t_idx].priority) * 10;
                }
                s
            };
            score(b).cmp(&score(a)).then_with(|| a.cmp(&b))
        });

        // Whoever has passed somebody walks on square to the way.
        for c_idx in 0..cooks.len() {
            let mut passes = core::mem::take(&mut cooks[c_idx].passes);
            passes
                .retain(|&other| cooks[other].pos.distance_to(cooks[c_idx].pos) <= PASSES_WITHIN_M);
            cooks[c_idx].passes = passes;
        }

        // Count active cooks per station at start of tick.
        let mut station_active = vec![0usize; layout.fixtures.len()];
        for c in &cooks {
            if let CookPhase::OpenDoor { task_idx, .. }
            | CookPhase::ProcessAtStation { task_idx, .. }
            | CookPhase::CloseDoor { task_idx, .. } = c.phase
            {
                let f_idx = fixture_map[&layout.tasks[task_idx].station_fixture_id];
                station_active[f_idx] += 1;
            }
        }

        // 3. Advance each cook in strict priority order. Whoever arrives at a station, and whoever is
        // let in there, goes straight on: up to three phases in one step. A step for each would add
        // half a second to every task and slow a busy station by that much per portion.
        let mut goes_on = vec![true; cooks.len()];
        for c_idx in priority_order.iter().flat_map(|&c_idx| [c_idx; 3]) {
            if !core::mem::take(&mut goes_on[c_idx]) {
                continue;
            }
            cooks[c_idx].yielding = false;
            cooks[c_idx].last_blocker = None;

            match cooks[c_idx].phase {
                CookPhase::Idle => {
                    if !step_out_of_doorway(c_idx, dt, layout, &nav, &mut cooks, &mut racks, &doors)
                        && !make_room(c_idx, dt, layout, &mut cooks, &racks, &doors)
                    {
                        step_idle_courtesy_yield(
                            c_idx, dt, layout, &nav, &mut cooks, &mut racks, &doors,
                        );
                    }
                    cooks[c_idx].lumbar_torque_nm = estimate_lumbar_torque_nm(
                        layout.cooks[c_idx].height_m,
                        layout.cooks[c_idx].torso_lever_arm_m,
                        0.0,
                        0.62 * layout.cooks[c_idx].height_m,
                        0.0,
                    );
                }
                CookPhase::FetchRack { task_idx, rack_idx } => {
                    let handle_a = cook_pos_behind_rack(
                        racks[rack_idx].pos,
                        racks[rack_idx].theta_rad,
                        0.5 * layout.racks[rack_idx].length_m,
                        layout.cooks[c_idx].radius_m,
                    );
                    let handle_b = cook_pos_behind_rack(
                        racks[rack_idx].pos,
                        wrap_angle_rad(racks[rack_idx].theta_rad + core::f64::consts::PI),
                        0.5 * layout.racks[rack_idx].length_m,
                        layout.cooks[c_idx].radius_m,
                    );
                    let goal = if cooks[c_idx].pos.distance_to(handle_a)
                        <= cooks[c_idx].pos.distance_to(handle_b)
                    {
                        handle_a
                    } else {
                        handle_b
                    };

                    if cooks[c_idx].pos.distance_to(goal) <= WAYPOINT_REACH_M + 0.06 {
                        if racks[rack_idx].held_by.is_none() {
                            racks[rack_idx].held_by = Some(c_idx);
                            cooks[c_idx].attached_rack = Some(rack_idx);
                            // Align rack heading away from cook so cook stands behind handle.
                            // A 20.5" x 26" speed rack is 180-degree symmetric: grabbing the
                            // opposite handle flips the logical forward axis without rotating the
                            // physical aluminum frame!
                            let to_rack = racks[rack_idx].pos.sub(cooks[c_idx].pos);
                            if let Some(dir) = to_rack.normalized() {
                                let desired_th = det::atan2(dir.y, dir.x);
                                let diff_fwd =
                                    shortest_angle_delta(racks[rack_idx].theta_rad, desired_th)
                                        .abs();
                                let flipped_th = wrap_angle_rad(
                                    racks[rack_idx].theta_rad + core::f64::consts::PI,
                                );
                                let diff_rev = shortest_angle_delta(flipped_th, desired_th).abs();
                                if diff_rev < diff_fwd {
                                    // Pure 180-degree relabeling of symmetric handle end.
                                    racks[rack_idx].theta_rad = flipped_th;
                                }
                                let cur_obb = layout.racks[rack_idx]
                                    .obb_at(racks[rack_idx].pos, racks[rack_idx].theta_rad);
                                let new_obb =
                                    layout.racks[rack_idx].obb_at(racks[rack_idx].pos, desired_th);
                                if check_candidate_move(
                                    c_idx,
                                    cooks[c_idx].pos,
                                    cooks[c_idx].pos,
                                    Some((rack_idx, cur_obb, new_obb)),
                                    layout,
                                    &cooks,
                                    &racks,
                                    &doors,
                                    0.0,
                                )
                                .is_none()
                                {
                                    racks[rack_idx].theta_rad = desired_th;
                                    cooks[c_idx].theta_rad = desired_th;
                                } else {
                                    cooks[c_idx].theta_rad = racks[rack_idx].theta_rad;
                                }
                            }
                            let fix = &layout.fixtures
                                [fixture_map[&layout.tasks[task_idx].station_fixture_id]];
                            let clear_r = 0.5 * layout.racks[rack_idx].width_m + 0.005;
                            cooks[c_idx].waypoints = nav.plan_waypoints(
                                racks[rack_idx].pos,
                                fix.service_point,
                                true,
                                clear_r,
                                layout,
                                &[],
                            );
                            cooks[c_idx].wp_index = 0;
                            cooks[c_idx].phase = CookPhase::TransitToStation { task_idx };
                        } else {
                            cooks[c_idx].yielding = true;
                            trackers[task_idx].queue_wait_s += dt;
                        }
                    } else {
                        step_mobile_cook(
                            c_idx,
                            task_idx,
                            goal,
                            dt,
                            layout,
                            &nav,
                            &mut cooks,
                            &mut racks,
                            &doors,
                            &mut trackers[task_idx],
                            &mut tick_conflicts,
                        );
                    }
                }
                CookPhase::TransitToStation { task_idx } => {
                    let fix_idx = fixture_map[&layout.tasks[task_idx].station_fixture_id];
                    let fix = &layout.fixtures[fix_idx];
                    let ref_pos = if let Some(r_idx) = cooks[c_idx].attached_rack {
                        racks[r_idx].pos
                    } else {
                        cooks[c_idx].pos
                    };
                    let reach =
                        arrival_reach_m(station_active[fix_idx], cooks[c_idx].attached_rack);
                    if ref_pos.distance_to(fix.service_point) <= reach {
                        cooks[c_idx].speed_m_s = 0.0;
                        cooks[c_idx].phase = CookPhase::WaitStation { task_idx };
                        goes_on[c_idx] = true;
                    } else {
                        step_mobile_cook(
                            c_idx,
                            task_idx,
                            fix.service_point,
                            dt,
                            layout,
                            &nav,
                            &mut cooks,
                            &mut racks,
                            &doors,
                            &mut trackers[task_idx],
                            &mut tick_conflicts,
                        );
                    }
                }
                CookPhase::WaitStation { task_idx } => {
                    let task = &layout.tasks[task_idx];
                    let fix_idx = fixture_map[&task.station_fixture_id];
                    let fix = &layout.fixtures[fix_idx];
                    let door_idx = task.door_id.as_ref().map(|id| door_map[id]);
                    let door_free = door_idx.is_none_or(|d| {
                        doors[d].owner_cook.is_none() || doors[d].owner_cook == Some(c_idx)
                    });
                    let (ref_pos, with_rack) = match cooks[c_idx].attached_rack {
                        Some(r_idx) => (racks[r_idx].pos, true),
                        None => (cooks[c_idx].pos, false),
                    };
                    let reach =
                        arrival_reach_m(station_active[fix_idx], cooks[c_idx].attached_rack);
                    let let_in = station_active[fix_idx] < fix.capacity && door_free;
                    if let_in && ref_pos.distance_to(fix.service_point) > reach {
                        // Whoever waited a little way off walks up to the station first.
                        let clear_r = 0.005
                            + cooks[c_idx]
                                .attached_rack
                                .map_or(layout.cooks[c_idx].radius_m, |r_idx| {
                                    0.5 * layout.racks[r_idx].width_m
                                });
                        cooks[c_idx].waypoints = nav.plan_waypoints(
                            ref_pos,
                            fix.service_point,
                            with_rack,
                            clear_r,
                            layout,
                            &[],
                        );
                        cooks[c_idx].wp_index = 0;
                        cooks[c_idx].best_wp_dist_m = f64::INFINITY;
                        cooks[c_idx].stall_ticks = 0;
                        cooks[c_idx].phase = CookPhase::TransitToStation { task_idx };
                        goes_on[c_idx] = true;
                    } else if let_in {
                        if let Some(prev_st) = last_station_task[fix_idx] {
                            if prev_st != task_idx {
                                realized_extra_edges.push((prev_st, task_idx));
                            }
                        }
                        station_active[fix_idx] += 1;
                        goes_on[c_idx] = true;
                        let delta_ang =
                            shortest_angle_delta(cooks[c_idx].theta_rad, fix.service_facing_rad);
                        if delta_ang.abs() >= 0.45 {
                            cooks[c_idx].pivot_count += 1;
                        }
                        cooks[c_idx].theta_rad = wrap_angle_rad(fix.service_facing_rad);
                        if let Some(d_idx) = door_idx {
                            doors[d_idx].owner_cook = Some(c_idx);
                            if task.door_open_fraction > 0.0 {
                                cooks[c_idx].phase = CookPhase::OpenDoor {
                                    task_idx,
                                    door_idx: d_idx,
                                };
                            } else {
                                cooks[c_idx].phase = CookPhase::ProcessAtStation {
                                    task_idx,
                                    door_idx: Some(d_idx),
                                };
                            }
                        } else {
                            cooks[c_idx].phase = CookPhase::ProcessAtStation {
                                task_idx,
                                door_idx: None,
                            };
                        }
                    } else {
                        cooks[c_idx].yielding = true;
                        trackers[task_idx].queue_wait_s += dt;
                        tick_conflicts.push((
                            OpenConflictKey {
                                kind: ConflictEventKind::StationQueueWait,
                                actor_id: layout.cooks[c_idx].cook_id.clone(),
                                blocker_id: fix.fixture_id.clone(),
                            },
                            cooks[c_idx].pos,
                        ));
                        if !step_out_of_doorway(
                            c_idx, dt, layout, &nav, &mut cooks, &mut racks, &doors,
                        ) {
                            make_room(c_idx, dt, layout, &mut cooks, &racks, &doors);
                        }
                    }
                }
                CookPhase::OpenDoor { task_idx, door_idx } => {
                    let target_u = layout.tasks[task_idx].door_open_fraction;
                    let u0 = doors[door_idx].u;
                    let u1 = (u0 + layout.doors[door_idx].open_slew_rate_per_s * dt).min(target_u);
                    if let Some(blocker) =
                        check_door_sweep_blocker(door_idx, u0, u1, layout, &cooks, &racks)
                    {
                        cooks[c_idx].yielding = true;
                        doors[door_idx].conflict_dwell_s += dt;
                        trackers[task_idx].door_conflict_s += dt;
                        tick_conflicts.push((
                            OpenConflictKey {
                                kind: ConflictEventKind::DoorSwingBlocked,
                                actor_id: layout.doors[door_idx].door_id.clone(),
                                blocker_id: blocker,
                            },
                            layout.doors[door_idx].geometry.hinge,
                        ));
                    } else {
                        doors[door_idx].u = u1;
                        trackers[task_idx].process_s += dt;
                        if (u1 - target_u).abs() <= 1.0e-6 {
                            cooks[c_idx].phase = CookPhase::ProcessAtStation {
                                task_idx,
                                door_idx: Some(door_idx),
                            };
                        }
                    }
                }
                CookPhase::ProcessAtStation { task_idx, door_idx } => {
                    let task = &layout.tasks[task_idx];
                    cooks[c_idx].lumbar_torque_nm = estimate_lumbar_torque_nm(
                        layout.cooks[c_idx].height_m,
                        layout.cooks[c_idx].torso_lever_arm_m,
                        task.carrying_mass_kg,
                        task.work_height_m,
                        0.0,
                    );

                    // Emergent doorway apron congestion check (purely geometric 26" pan extraction zone):
                    let apron_blocker = door_idx.and_then(|d_idx| {
                        if doors[d_idx].u > 0.01 {
                            check_door_apron_intruder(
                                d_idx,
                                c_idx,
                                cooks[c_idx].attached_rack,
                                layout,
                                &cooks,
                                &racks,
                            )
                        } else {
                            None
                        }
                    });

                    if let (Some(d_idx), Some(blocker)) = (door_idx, apron_blocker) {
                        // Aisle congestion intrudes into the open doorway extraction zone:
                        // pan handling pauses and the door physically remains held open u(t) > 0!
                        cooks[c_idx].yielding = true;
                        doors[d_idx].conflict_dwell_s += dt;
                        trackers[task_idx].door_conflict_s += dt;
                        tick_conflicts.push((
                            OpenConflictKey {
                                kind: ConflictEventKind::DoorHoldCongestion,
                                actor_id: layout.doors[d_idx].door_id.clone(),
                                blocker_id: blocker,
                            },
                            layout.doors[d_idx].geometry.hinge,
                        ));
                    } else {
                        cooks[c_idx].remaining_process_s =
                            (cooks[c_idx].remaining_process_s - dt).max(0.0);
                        trackers[task_idx].process_s += dt;
                        if cooks[c_idx].remaining_process_s <= 1.0e-9 {
                            if let Some(d_idx) = door_idx {
                                if doors[d_idx].u > 1.0e-6 {
                                    cooks[c_idx].phase = CookPhase::CloseDoor {
                                        task_idx,
                                        door_idx: d_idx,
                                    };
                                } else {
                                    doors[d_idx].owner_cook = None;
                                    complete_task(
                                        c_idx,
                                        task_idx,
                                        t_s + dt,
                                        tick + 1,
                                        layout,
                                        &fixture_map,
                                        &mut cooks,
                                        &mut trackers,
                                        &mut last_station_task,
                                        &mut last_rack_task,
                                    );
                                }
                            } else {
                                complete_task(
                                    c_idx,
                                    task_idx,
                                    t_s + dt,
                                    tick + 1,
                                    layout,
                                    &fixture_map,
                                    &mut cooks,
                                    &mut trackers,
                                    &mut last_station_task,
                                    &mut last_rack_task,
                                );
                            }
                        }
                    }
                }
                CookPhase::CloseDoor { task_idx, door_idx } => {
                    let u0 = doors[door_idx].u;
                    let u1 = (u0 - layout.doors[door_idx].close_slew_rate_per_s * dt).max(0.0);
                    let sweep_blocker =
                        check_door_sweep_blocker(door_idx, u0, u1, layout, &cooks, &racks);
                    let apron_blocker = check_door_apron_intruder(
                        door_idx,
                        c_idx,
                        cooks[c_idx].attached_rack,
                        layout,
                        &cooks,
                        &racks,
                    );
                    if let Some(blocker) = sweep_blocker.or(apron_blocker) {
                        cooks[c_idx].yielding = true;
                        doors[door_idx].conflict_dwell_s += dt;
                        trackers[task_idx].door_conflict_s += dt;
                        tick_conflicts.push((
                            OpenConflictKey {
                                kind: ConflictEventKind::DoorSwingBlocked,
                                actor_id: layout.doors[door_idx].door_id.clone(),
                                blocker_id: blocker,
                            },
                            layout.doors[door_idx].geometry.hinge,
                        ));
                    } else {
                        doors[door_idx].u = u1;
                        trackers[task_idx].process_s += dt;
                        if u1 <= 1.0e-6 {
                            doors[door_idx].u = 0.0;
                            doors[door_idx].owner_cook = None;
                            complete_task(
                                c_idx,
                                task_idx,
                                t_s + dt,
                                tick + 1,
                                layout,
                                &fixture_map,
                                &mut cooks,
                                &mut trackers,
                                &mut last_station_task,
                                &mut last_rack_task,
                            );
                        }
                    }
                }
            }
        }

        // 4. Independent zero-interpenetration audit using `fs-contact` broad-phase.
        let (frame_pen_mm, bp_pruned, bp_checked) =
            audit_frame_penetration_mm(layout, &cooks, &racks, &doors, cancel)?;
        total_bp_pruned += bp_pruned;
        total_bp_checked += bp_checked;
        if frame_pen_mm > max_penetration_mm {
            max_penetration_mm = frame_pen_mm;
        }
        if frame_pen_mm >= MAX_ADMITTED_PENETRATION_MM {
            return Err(KitchenFlowError::PenetrationInvariantViolated {
                tick,
                penetration_mm: frame_pen_mm,
            });
        }

        // 5. Integrate Gosney–Olama (`KM4.2`) doorway thermal infiltration for every door!
        for (d_idx, door_spec) in layout.doors.iter().enumerate() {
            let u = doors[d_idx].u;
            let inf = evaluate_door_infiltration(
                door_spec,
                u,
                layout.ambient_temp_k,
                layout.ambient_rh,
                layout.barometric_pressure_pa,
            );
            doors[d_idx].open_integral_s += u * dt;
            if u > 0.01 {
                doors[d_idx].open_duration_s += dt;
            }
            doors[d_idx].infiltration_energy_j += inf.penalty_power_w * dt;
            doors[d_idx].signed_enclosure_energy_j += inf.signed_total_power_w * dt;
            doors[d_idx].frost_fusion_energy_j += inf.frost_fusion_power_w * dt;
            doors[d_idx].last_infiltration_w = inf.penalty_power_w;
        }

        // 6. Accumulate ergonomics, congestion flux grid, station occupancy, and conflict logs.
        for c in &cooks {
            peak_lumbar_nm = peak_lumbar_nm.max(c.lumbar_torque_nm);
            sum_lumbar_nm += c.lumbar_torque_nm;
            lumbar_samples += 1;
            let ix = ((c.pos.x / hm_cell).floor() as isize).clamp(0, hm_nx as isize - 1) as usize;
            let iy = ((c.pos.y / hm_cell).floor() as isize).clamp(0, hm_ny as isize - 1) as usize;
            hm_agent_s[iy * hm_nx + ix] += dt;
        }

        for (f_idx, &occ) in station_active.iter().enumerate() {
            station_occupied_s[f_idx] += occ as f64 * dt;
            if occ > station_peak_occ[f_idx] {
                station_peak_occ[f_idx] = occ;
            }
        }

        // Coalesce contiguous conflict events & increment heatmap conflict cells.
        let mut next_active_conflicts: Vec<(OpenConflictKey, usize)> = Vec::new();
        for (key, pos) in tick_conflicts {
            let ix = ((pos.x / hm_cell).floor() as isize).clamp(0, hm_nx as isize - 1) as usize;
            let iy = ((pos.y / hm_cell).floor() as isize).clamp(0, hm_ny as isize - 1) as usize;
            hm_conflicts[iy * hm_nx + ix] = hm_conflicts[iy * hm_nx + ix].saturating_add(1);

            if let Some(&(_, ev_idx)) = active_conflicts.iter().find(|(k, _)| *k == key) {
                conflict_events[ev_idx].duration_ms =
                    conflict_events[ev_idx].duration_ms.saturating_add(dt_ms);
                next_active_conflicts.push((key, ev_idx));
            } else {
                let ev_idx = conflict_events.len();
                conflict_events.push(SpatialConflictEvent {
                    t_ms,
                    kind: key.kind,
                    actor_id: key.actor_id.clone(),
                    blocker_id: key.blocker_id.clone(),
                    x_mm: (pos.x * 1000.0).round() as i32,
                    y_mm: (pos.y * 1000.0).round() as i32,
                    duration_ms: dt_ms,
                });
                next_active_conflicts.push((key, ev_idx));
            }
        }
        active_conflicts = next_active_conflicts;

        // 7. Record sampled replay frame, door `u(t)` trace, and station occupancy sample.
        let all_done = !trackers.is_empty() && trackers.iter().all(|t| t.completed);
        let doors_all_closed = doors.iter().all(|d| d.u <= 1.0e-6);
        let should_sample = tick % sample_stride_ticks == 0 || (all_done && doors_all_closed);

        if should_sample {
            for (d_idx, d) in doors.iter_mut().enumerate() {
                d.opening_samples.push((t_ms, d.u));
                let _ = d_idx;
            }
            for (f_idx, &occ) in station_active.iter().enumerate() {
                station_samples[f_idx].push((t_ms, occ as u16));
            }
            frames.push(build_replay_frame(t_ms, layout, &cooks, &racks, &doors));
        }

        executed_ticks = tick + 1;
        if all_done && doors_all_closed {
            break;
        }
        tick += 1;
    }

    // 8. Feed realized task intervals into max-plus tropical critical-path analysis!
    let mut latencies_s = Vec::with_capacity(layout.tasks.len());
    let mut release_times_s = Vec::with_capacity(layout.tasks.len());
    let mut task_metrics = Vec::with_capacity(layout.tasks.len());
    let mut dock_out_ticks = Vec::new();
    let mut all_finish_ticks = Vec::new();
    let mut total_meals_served = 0u32;

    for (idx, task) in layout.tasks.iter().enumerate() {
        let tr = &trackers[idx];
        let realized_lat = if tr.completed {
            (tr.finish_s - tr.start_s).max(0.0)
        } else {
            (executed_ticks as f64 * dt - tr.start_s).max(task.process_duration_s)
        };
        latencies_s.push(realized_lat);
        // A successor of unattended time is released when that time has passed, so the critical
        // chain starts anew behind it.
        let rested_s = task
            .predecessors
            .iter()
            .filter(|&&p| layout.tasks[p].unattended_s > 0.0 && trackers[p].completed)
            .map(|&p| trackers[p].finish_s + layout.tasks[p].unattended_s)
            .fold(task.release_time_s, f64::max);
        release_times_s.push(rested_s);

        if tr.completed {
            all_finish_ticks.push(tr.finish_tick);
            if task.is_dock_out {
                dock_out_ticks.push(tr.finish_tick);
            }
            total_meals_served = total_meals_served.saturating_add(task.meals_served);
        }
        task_metrics.push(RealizedTaskMetrics {
            task_index: idx,
            task_id: task.task_id.clone(),
            start_s: tr.start_s,
            finish_s: tr.finish_s,
            transit_s: tr.transit_s,
            queue_wait_s: tr.queue_wait_s,
            aisle_yield_s: tr.aisle_yield_s,
            door_conflict_s: tr.door_conflict_s,
            process_s: tr.process_s,
            realized_latency_s: realized_lat,
        });
    }

    let mut realized_dag =
        TropicalTaskDag::with_release_times(latencies_s, release_times_s.clone());
    for (idx, task) in layout.tasks.iter().enumerate() {
        for &pred in &task.predecessors {
            realized_dag.add_edge(pred, idx);
        }
    }
    for (u, v) in realized_extra_edges {
        // Keep DAG acyclic even if a caller specifies reversed task indices.
        if trackers[u].finish_tick <= trackers[v].finish_tick && u != v {
            realized_dag.add_edge(u, v);
        }
    }
    let critical_path = match realized_dag.critical_path() {
        Ok(cp) => cp,
        Err(_) => {
            // Fall back to explicit task-graph precedence edges if a realized serialization tie
            // created a zero-tick cycle.
            let mut clean_dag = TropicalTaskDag::with_release_times(
                task_metrics.iter().map(|m| m.realized_latency_s).collect(),
                release_times_s,
            );
            for (idx, task) in layout.tasks.iter().enumerate() {
                for &pred in &task.predecessors {
                    clean_dag.add_edge(pred, idx);
                }
            }
            clean_dag.critical_path()?
        }
    };

    let finish_ref = if dock_out_ticks.is_empty() {
        &all_finish_ticks
    } else {
        &dock_out_ticks
    };
    let p50_dock_out_tick = deterministic_percentile_u64(finish_ref, 50);
    let p95_dock_out_tick = deterministic_percentile_u64(finish_ref, 95);

    let total_walk_distance_m: f64 = cooks.iter().map(|c| c.total_distance_m).sum();
    let total_steps = total_walk_distance_m / DEFAULT_STRIDE_LENGTH_M;
    let total_pivots: u64 = cooks.iter().map(|c| c.pivot_count).sum();
    let steps_per_100_meals = if total_meals_served > 0 {
        total_steps * 100.0 / f64::from(total_meals_served)
    } else {
        total_steps
    };
    let pivot_vs_step_ratio = if total_steps > 1.0e-6 {
        total_pivots as f64 / total_steps
    } else {
        0.0
    };
    let total_aisle_yield_s: f64 = cooks.iter().map(|c| c.total_yield_s).sum();

    let door_traces: Vec<DoorThermalTrace> = layout
        .doors
        .iter()
        .enumerate()
        .map(|(i, spec)| {
            let d = &doors[i];
            DoorThermalTrace {
                door_id: spec.door_id.clone(),
                fixture_id: spec.fixture_id.clone(),
                kind: spec.kind,
                open_integral_s: d.open_integral_s,
                open_duration_s: d.open_duration_s,
                conflict_dwell_s: d.conflict_dwell_s,
                infiltration_energy_j: d.infiltration_energy_j,
                infiltration_btu: d.infiltration_energy_j / JOULES_PER_BTU,
                signed_enclosure_energy_j: d.signed_enclosure_energy_j,
                frost_fusion_energy_j: d.frost_fusion_energy_j,
                opening_samples: d.opening_samples.clone(),
            }
        })
        .collect();

    let door_conflict_dwell_s: f64 = door_traces.iter().map(|d| d.conflict_dwell_s).sum();
    let total_door_open_integral_s: f64 = door_traces.iter().map(|d| d.open_integral_s).sum();
    let total_infiltration_j: f64 = door_traces.iter().map(|d| d.infiltration_energy_j).sum();
    let total_infiltration_btu = total_infiltration_j / JOULES_PER_BTU;

    let station_occupancy: Vec<StationOccupancySeries> = layout
        .fixtures
        .iter()
        .enumerate()
        .map(|(i, fix)| StationOccupancySeries {
            fixture_id: fix.fixture_id.clone(),
            station_kind: fix.station_kind,
            occupied_cook_s: station_occupied_s[i],
            peak_occupancy: station_peak_occ[i],
            samples: station_samples[i].clone(),
        })
        .collect();

    let mean_lumbar_nm = if lumbar_samples > 0 {
        sum_lumbar_nm / lumbar_samples as f64
    } else {
        0.0
    };

    let report = SpatialSimReport {
        scenario_id: layout.scenario_id.clone(),
        total_ticks: executed_ticks,
        simulated_duration_s: executed_ticks as f64 * dt,
        completed_tasks: trackers.iter().filter(|t| t.completed).count(),
        total_tasks: layout.tasks.len(),
        total_meals_served,
        p50_dock_out_tick,
        p95_dock_out_tick,
        critical_path,
        total_walk_distance_m,
        steps_per_100_meals,
        pivot_vs_step_ratio,
        total_aisle_yield_s,
        door_conflict_dwell_s,
        total_door_open_integral_s,
        total_infiltration_j,
        total_infiltration_btu,
        max_penetration_mm,
        peak_lumbar_torque_nm: peak_lumbar_nm,
        ergonomics: ErgonomicTorqueSummary {
            evidence_color: ERGONOMIC_EVIDENCE_COLOR,
            estimator_id: ERGONOMIC_ESTIMATOR_ID,
            dispersion: ERGONOMIC_ESTIMATOR_DISPERSION,
            disclaimer: ERGONOMIC_NO_CLAIM,
            peak_lumbar_torque_nm: peak_lumbar_nm,
            mean_lumbar_torque_nm: mean_lumbar_nm,
        },
        door_traces,
        task_metrics,
        station_occupancy,
        broad_phase_pruned_pairs: total_bp_pruned,
        broad_phase_checked_pairs: total_bp_checked,
    };

    // Build Pass-P9 structured numeric congestion-heatmap contour grid.
    let flux_milli: Vec<u64> = hm_agent_s
        .iter()
        .map(|&a_s| ((a_s / hm_cell_area) * 1000.0).round() as u64)
        .collect();
    let max_flux = flux_milli.iter().copied().max().unwrap_or(0);
    let mut iso_levels = Vec::new();
    if max_flux > 0 {
        for pct in [25u64, 50u64, 75u64] {
            let thr = (max_flux * pct / 100).max(1);
            let mut cells = Vec::new();
            for iy in 0..hm_ny {
                for ix in 0..hm_nx {
                    if flux_milli[iy * hm_nx + ix] >= thr {
                        cells.push((ix as u32, iy as u32));
                    }
                }
            }
            iso_levels.push((thr, cells));
        }
    }

    let congestion_contour = CongestionContourGridV1 {
        scenario_id: layout.scenario_id.clone(),
        nx: hm_nx,
        ny: hm_ny,
        cell_size_mm: (hm_cell * 1000.0).round() as u32,
        origin_x_mm: 0,
        origin_y_mm: 0,
        flux_milli_agent_s_per_m2: flux_milli,
        conflict_counts: hm_conflicts,
        iso_levels,
    };

    let replay = SimReplayPayloadV1 {
        scenario_id: layout.scenario_id.clone(),
        room_width_mm: (layout.room_width_m * 1000.0).round() as i32,
        room_depth_mm: (layout.room_depth_m * 1000.0).round() as i32,
        dt_ms,
        sample_interval_ms,
        report: report.clone(),
        conflict_events: conflict_events.clone(),
        frames,
    };

    Ok(KitchenSpatialOutcome {
        report,
        conflict_events,
        replay,
        congestion_contour,
    })
}

fn active_task_of(phase: CookPhase) -> Option<usize> {
    match phase {
        CookPhase::Idle => None,
        CookPhase::FetchRack { task_idx, .. }
        | CookPhase::TransitToStation { task_idx }
        | CookPhase::WaitStation { task_idx }
        | CookPhase::OpenDoor { task_idx, .. }
        | CookPhase::ProcessAtStation { task_idx, .. }
        | CookPhase::CloseDoor { task_idx, .. } => Some(task_idx),
    }
}

#[allow(clippy::too_many_arguments)]
fn complete_task(
    c_idx: usize,
    task_idx: usize,
    finish_s: f64,
    finish_tick: u64,
    layout: &KitchenLayout,
    fixture_map: &HashMap<String, usize>,
    cooks: &mut [CookState],
    trackers: &mut [TaskTracker],
    last_station_task: &mut [Option<usize>],
    last_rack_task: &mut [Option<usize>],
) {
    trackers[task_idx].completed = true;
    trackers[task_idx].finish_s = finish_s;
    trackers[task_idx].finish_tick = finish_tick;
    let f_idx = fixture_map[&layout.tasks[task_idx].station_fixture_id];
    last_station_task[f_idx] = Some(task_idx);
    if let Some(r_idx) = layout.tasks[task_idx].rack_id {
        last_rack_task[r_idx] = Some(task_idx);
    }
    cooks[c_idx].last_completed_task = Some(task_idx);
    cooks[c_idx].phase = CookPhase::Idle;
    cooks[c_idx].speed_m_s = 0.0;
}

/// Advance one walking or speed-rack-pushing cook by `dt` using continuous swept
/// collision-free candidate steering, non-holonomic caster turning limits, pan-load
/// inertia, and emergent aisle priority/retreat negotiation.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn step_mobile_cook(
    c_idx: usize,
    task_idx: usize,
    final_goal: Vec2,
    dt: f64,
    layout: &KitchenLayout,
    nav: &NavGrid,
    cooks: &mut [CookState],
    racks: &mut [RackState],
    doors: &[DoorState],
    tracker: &mut TaskTracker,
    tick_conflicts: &mut Vec<(OpenConflictKey, Vec2)>,
) {
    let cook_spec = &layout.cooks[c_idx];
    let attached = cooks[c_idx].attached_rack;
    let cur_ref = if let Some(r_idx) = attached {
        racks[r_idx].pos
    } else {
        cooks[c_idx].pos
    };

    // Advance waypoint index when close.
    while cooks[c_idx].wp_index + 1 < cooks[c_idx].waypoints.len()
        && cur_ref.distance_to(cooks[c_idx].waypoints[cooks[c_idx].wp_index]) <= WAYPOINT_REACH_M
    {
        cooks[c_idx].wp_index += 1;
    }
    let target_wp = cooks[c_idx]
        .waypoints
        .get(cooks[c_idx].wp_index)
        .copied()
        .unwrap_or(final_goal);

    // Kinematic & inertial caps (pan-load inertia & caster rolling resistance for speed racks!).
    let (v_cap, a_cap, push_force_eff) = if let Some(r_idx) = attached {
        let rspec = &layout.racks[r_idx];
        let total_mass = rspec.total_mass_kg();
        let f_roll = rspec.rolling_friction_coeff * total_mass * STANDARD_GRAVITY_M_S2;
        let net_force = (cook_spec.push_force_n - f_roll).max(12.0);
        let a_rack = (net_force / total_mass).clamp(0.20, 1.80);
        let v_rack = cook_spec.max_speed_m_s / (1.0 + 0.008 * total_mass);
        (v_rack, a_rack, f_roll + total_mass * a_rack * 0.25)
    } else {
        let carry = layout.tasks[task_idx].carrying_mass_kg;
        let v_carry = cook_spec.max_speed_m_s / (1.0 + 0.015 * carry);
        let pace = if side_on_beside(c_idx, layout, cooks).is_some() {
            SIDE_ON_PACE
        } else {
            1.0
        };
        (v_carry * pace, 2.4, 0.0)
    };

    let target_speed = (cooks[c_idx].speed_m_s + a_cap * dt).min(v_cap);
    let dist_to_wp = cur_ref.distance_to(target_wp);
    let ds_nom = (target_speed * dt).min(dist_to_wp.max(0.05));

    cooks[c_idx].lumbar_torque_nm = estimate_lumbar_torque_nm(
        cook_spec.height_m,
        cook_spec.torso_lever_arm_m,
        if attached.is_some() {
            0.0
        } else {
            layout.tasks[task_idx].carrying_mass_kg
        },
        0.60 * cook_spec.height_m,
        push_force_eff,
    );

    let desired_dir = target_wp.sub(cur_ref);
    let desired_norm = desired_dir.norm();
    let base_ang = if desired_norm > 1.0e-6 {
        det::atan2(desired_dir.y, desired_dir.x)
    } else {
        cooks[c_idx].theta_rad
    };
    let (pulling_rack, travel_u) = if let Some(r_idx) = attached {
        let fwd_u = Vec2::unit_from_angle(racks[r_idx].theta_rad);
        let pulling = desired_norm > 1.0e-6 && desired_dir.dot(fwd_u) < -0.5 * desired_norm;
        let tu = if pulling { fwd_u.scale(-1.0) } else { fwd_u };
        (pulling, tu)
    } else {
        (false, Vec2::unit_from_angle(base_ang))
    };

    // If currently in an active geometric retreat to clear an open doorway / narrow aisle,
    // keep backing cleanly until clear, then enter a polite yield hold.
    if cooks[c_idx].retreat_ticks_remaining > 0 {
        cooks[c_idx].retreat_ticks_remaining -= 1;
        let retreat_ang = det::atan2(cooks[c_idx].retreat_dir.y, cooks[c_idx].retreat_dir.x);
        let moved_back = try_apply_steering_step(
            c_idx,
            attached,
            retreat_ang,
            0.65 * v_cap * dt,
            dt,
            layout,
            cooks,
            racks,
            doors,
            true,
        );
        cooks[c_idx].yielding = true;
        cooks[c_idx].total_yield_s += dt;
        tracker.aisle_yield_s += dt;
        let blocker = cooks[c_idx]
            .last_blocker
            .clone()
            .unwrap_or_else(|| "corridor_congestion".to_string());
        let kind = if attached.is_some() {
            ConflictEventKind::RackTurningYield
        } else {
            ConflictEventKind::AisleYield
        };
        tick_conflicts.push((
            OpenConflictKey {
                kind,
                actor_id: layout.cooks[c_idx].cook_id.clone(),
                blocker_id: blocker,
            },
            cooks[c_idx].pos,
        ));
        if cooks[c_idx].retreat_ticks_remaining == 0 || !moved_back {
            cooks[c_idx].retreat_ticks_remaining = 0;
            cooks[c_idx].wait_hold_ticks = 24;
            let new_ref = attached.map_or(cooks[c_idx].pos, |r| racks[r].pos);
            cooks[c_idx].best_wp_dist_m = new_ref.distance_to(target_wp);
            cooks[c_idx].stall_ticks = 0;
        }
        return;
    }

    // Polite yield hold after backing clear of a congested narrow aisle or open doorway:
    // re-checks forward corridor clearance every tick and resumes immediately once clear!
    if cooks[c_idx].wait_hold_ticks > 0 {
        let fwd_check = dist_to_wp.min(if attached.is_some() { 2.0 } else { 1.4 });
        let corridor_clear = if let Some(r_idx) = attached {
            let rspec = &layout.racks[r_idx];
            let heading = racks[r_idx].theta_rad;
            let r0_obb = rspec.obb_at(racks[r_idx].pos, heading);
            let s_rpos = racks[r_idx].pos.add(travel_u.scale(fwd_check));
            let s_robb = rspec.obb_at(s_rpos, heading);
            let s_cpos =
                cook_pos_behind_rack(s_rpos, heading, 0.5 * rspec.length_m, cook_spec.radius_m);
            check_candidate_move_detailed(
                c_idx,
                cooks[c_idx].pos,
                s_cpos,
                Some((r_idx, r0_obb, s_robb)),
                layout,
                cooks,
                racks,
                doors,
                0.0,
                true,
            )
            .is_none()
        } else {
            let s_cpos = cooks[c_idx].pos.add(travel_u.scale(fwd_check));
            check_candidate_move_detailed(
                c_idx,
                cooks[c_idx].pos,
                s_cpos,
                None,
                layout,
                cooks,
                racks,
                doors,
                0.0,
                true,
            )
            .is_none()
        };

        if corridor_clear {
            cooks[c_idx].wait_hold_ticks = 0;
            cooks[c_idx].best_wp_dist_m = dist_to_wp;
            cooks[c_idx].stall_ticks = 0;
        } else {
            cooks[c_idx].wait_hold_ticks -= 1;
            cooks[c_idx].speed_m_s = 0.0;
            cooks[c_idx].yielding = true;
            cooks[c_idx].total_yield_s += dt;
            tracker.aisle_yield_s += dt;
            let blocker = cooks[c_idx]
                .last_blocker
                .clone()
                .unwrap_or_else(|| "corridor_yield".to_string());
            let kind = if layout.doors.iter().any(|d| d.door_id == blocker) {
                ConflictEventKind::DoorSwingBlocked
            } else if attached.is_some() {
                ConflictEventKind::RackTurningYield
            } else {
                ConflictEventKind::AisleYield
            };
            tick_conflicts.push((
                OpenConflictKey {
                    kind,
                    actor_id: layout.cooks[c_idx].cook_id.clone(),
                    blocker_id: blocker,
                },
                cooks[c_idx].pos,
            ));
            return;
        }
    }

    // Track real progress toward waypoint to catch zero-progress lateral jiggling in tight aisles!
    if dist_to_wp < cooks[c_idx].best_wp_dist_m - 0.05 {
        cooks[c_idx].best_wp_dist_m = dist_to_wp;
        cooks[c_idx].stall_ticks = 0;
    } else {
        cooks[c_idx].stall_ticks = cooks[c_idx].stall_ticks.saturating_add(1);
    }

    if cooks[c_idx].stall_ticks >= 6
        && !pass_side_on(c_idx, travel_u, final_goal, layout, cooks, nav)
    {
        cooks[c_idx].stall_ticks = 0;
        cooks[c_idx].speed_m_s = 0.0;
        cooks[c_idx].yielding = true;
        cooks[c_idx].total_yield_s += dt;
        tracker.aisle_yield_s += dt;
        cooks[c_idx].retreat_dir = travel_u.scale(-1.0);
        cooks[c_idx].retreat_ticks_remaining = if attached.is_some() { 8 } else { 4 };
        let blocker = cooks[c_idx]
            .last_blocker
            .clone()
            .unwrap_or_else(|| "corridor_stall".to_string());
        tick_conflicts.push((
            OpenConflictKey {
                kind: if attached.is_some() {
                    ConflictEventKind::RackTurningYield
                } else {
                    ConflictEventKind::AisleYield
                },
                actor_id: layout.cooks[c_idx].cook_id.clone(),
                blocker_id: blocker,
            },
            cooks[c_idx].pos,
        ));
        if attached.is_none() {
            replan_around_dynamic_blockers(
                c_idx, cur_ref, final_goal, attached, layout, cooks, racks, doors, nav,
            );
        }
        return;
    }

    // Long-range lookahead detects open doors, extraction aprons, and oncoming crew early so
    // non-holonomic 20.5"x26" speed racks smoothly lane-change when room exists (e.g. 48")
    // while detecting true geometric obstruction in tight corridors (e.g. 36").
    let fwd_long = dist_to_wp.min(if attached.is_some() { 2.0 } else { 1.4 });
    let ahead_blk = if let Some(r_idx) = attached {
        let rspec = &layout.racks[r_idx];
        let heading = racks[r_idx].theta_rad;
        let r0_obb = rspec.obb_at(racks[r_idx].pos, heading);
        let l_rpos = racks[r_idx].pos.add(travel_u.scale(fwd_long));
        let l_robb = rspec.obb_at(l_rpos, heading);
        let l_cpos =
            cook_pos_behind_rack(l_rpos, heading, 0.5 * rspec.length_m, cook_spec.radius_m);
        check_candidate_move_detailed(
            c_idx,
            cooks[c_idx].pos,
            l_cpos,
            Some((r_idx, r0_obb, l_robb)),
            layout,
            cooks,
            racks,
            doors,
            0.0,
            true,
        )
    } else {
        let l_cpos = cooks[c_idx].pos.add(travel_u.scale(fwd_long));
        check_candidate_move_detailed(
            c_idx,
            cooks[c_idx].pos,
            l_cpos,
            None,
            layout,
            cooks,
            racks,
            doors,
            0.0,
            true,
        )
    };

    let mut first_blocker: Option<String> = ahead_blk.as_ref().map(|(id, _)| id.clone());
    let away_perp: Option<Vec2> = ahead_blk.and_then(|(_, opt_pos)| {
        opt_pos.map(|bp| {
            let mut perp = travel_u.perp_ccw();
            if bp.sub(cur_ref).dot(perp) > 0.0 {
                perp = perp.scale(-1.0);
            }
            perp
        })
    });

    // Assemble candidate next poses:
    // (a) Standard non-holonomic rolling / walking steering angles;
    // (b) 4-swivel-caster parallel lane-crabbing & narrow-aisle pulling for speed racks;
    // (c) Parallel glide along current corridor heading.
    let offsets_deg: [f64; 9] = [0.0, 14.0, -14.0, 28.0, -28.0, 48.0, -48.0, 72.0, -72.0];
    let mut best_pose: Option<(f64, Vec2, Option<(usize, Obb2D, Obb2D)>, f64)> = None;

    if !pulling_rack {
        for &deg in &offsets_deg {
            let ang = wrap_angle_rad(base_ang + deg * core::f64::consts::PI / 180.0);
            for &speed_frac in &[1.0_f64, 0.55_f64] {
                let step_len = ds_nom * speed_frac;
                if let Some((cand_c, cand_r, cand_th)) = propose_pose(
                    c_idx, attached, ang, step_len, dt, layout, cooks, racks, false,
                ) {
                    if let Some((b_id, _)) = check_candidate_move_detailed(
                        c_idx,
                        cooks[c_idx].pos,
                        cand_c,
                        cand_r,
                        layout,
                        cooks,
                        racks,
                        doors,
                        0.0,
                        false,
                    ) {
                        if deg == 0.0 && speed_frac == 1.0 && first_blocker.is_none() {
                            first_blocker = Some(b_id);
                        }
                        continue;
                    }
                    let cand_travel_u = Vec2::unit_from_angle(cand_th);
                    let score = score_candidate_pose(
                        c_idx,
                        cur_ref,
                        target_wp,
                        cand_c,
                        cand_r,
                        cand_th,
                        cand_travel_u,
                        deg.abs(),
                        away_perp,
                        layout,
                        cooks,
                        racks,
                        doors,
                    );
                    if best_pose.is_none_or(|(bs, _, _, _)| score > bs) {
                        best_pose = Some((score, cand_c, cand_r, cand_th));
                    }
                }
            }
        }
    }

    // Swivel-caster parallel lane-crabbing (including fine alignment steps for 48" corridors
    // past open combi doors) + straight parallel push/pull glide along corridor axis.
    if let Some(r_idx) = attached {
        let rspec = &layout.racks[r_idx];
        let r0_pos = racks[r_idx].pos;
        let r0_th = racks[r_idx].theta_rad;
        let r0_obb = rspec.obb_at(r0_pos, r0_th);
        let eff_ds = if pulling_rack { 0.85 * ds_nom } else { ds_nom };

        let mut crab_targets: Vec<(Vec2, f64)> = vec![
            (r0_pos.add(travel_u.scale(eff_ds)), 1.0),
            (r0_pos.add(travel_u.scale(0.55 * eff_ds)), 2.0),
        ];
        let lat_basis = away_perp.unwrap_or_else(|| travel_u.perp_ccw());
        if away_perp.is_some() || pulling_rack {
            for &lat_sign in &[1.0_f64, -1.0_f64] {
                for &(ff, lf) in &[
                    (0.95_f64, 0.06_f64),
                    (0.90, 0.12),
                    (0.85, 0.22),
                    (0.75, 0.35),
                    (0.70, 0.50),
                    (0.45, 0.65),
                    (0.0, 0.65),
                    (0.0, 0.25),
                    (0.0, 0.10),
                ] {
                    let delta = travel_u
                        .scale(eff_ds * ff)
                        .add(lat_basis.scale(eff_ds * lat_sign * lf));
                    crab_targets.push((r0_pos.add(delta), 5.0));
                }
            }
        }
        for (r1_pos, deg_pen) in crab_targets {
            let c1_pos =
                cook_pos_behind_rack(r1_pos, r0_th, 0.5 * rspec.length_m, cook_spec.radius_m);
            let r1_obb = rspec.obb_at(r1_pos, r0_th);
            let cand_r = Some((r_idx, r0_obb, r1_obb));
            if check_candidate_move_detailed(
                c_idx,
                cooks[c_idx].pos,
                c1_pos,
                cand_r,
                layout,
                cooks,
                racks,
                doors,
                0.0,
                false,
            )
            .is_some()
            {
                continue;
            }
            let score = score_candidate_pose(
                c_idx, cur_ref, target_wp, c1_pos, cand_r, r0_th, travel_u, deg_pen, away_perp,
                layout, cooks, racks, doors,
            );
            if best_pose.is_none_or(|(bs, _, _, _)| score > bs) {
                best_pose = Some((score, c1_pos, cand_r, r0_th));
            }
        }
    }

    if let Some((_score, c1, rack_move, new_th)) = best_pose {
        let travel = cooks[c_idx].pos.distance_to(c1);
        let ang_change = shortest_angle_delta(cooks[c_idx].theta_rad, new_th).abs();
        if ang_change >= 0.45 && travel < 0.15 {
            cooks[c_idx].pivot_count += 1;
        }
        cooks[c_idx].total_distance_m += travel;
        cooks[c_idx].speed_m_s = travel / dt;
        cooks[c_idx].pos = c1;
        cooks[c_idx].theta_rad = new_th;
        if let Some((r_idx, _, r1_obb)) = rack_move {
            racks[r_idx].pos = r1_obb.center;
            racks[r_idx].theta_rad = r1_obb.theta_rad;
        }
        cooks[c_idx].blocked_ticks = 0;
        if let Some(ref b) = first_blocker {
            cooks[c_idx].last_blocker = Some(b.clone());
        }
        let Some(other) = side_on_beside(c_idx, layout, cooks) else {
            tracker.transit_s += dt;
            return;
        };
        // Passing side-on takes longer than walking: the two are in each other's way.
        cooks[c_idx].yielding = true;
        cooks[c_idx].total_yield_s += dt;
        tracker.aisle_yield_s += dt;
        tick_conflicts.push((
            OpenConflictKey {
                kind: ConflictEventKind::AisleYield,
                actor_id: layout.cooks[c_idx].cook_id.clone(),
                blocker_id: layout.cooks[other].cook_id.clone(),
            },
            cooks[c_idx].pos,
        ));
        return;
    }

    // All forward/sidestep candidates were physically blocked -> emergent yield & retreat!
    cooks[c_idx].speed_m_s = 0.0;
    cooks[c_idx].yielding = true;
    cooks[c_idx].blocked_ticks = cooks[c_idx].blocked_ticks.saturating_add(1);
    cooks[c_idx].total_yield_s += dt;
    tracker.aisle_yield_s += dt;

    let blocker_id = first_blocker.unwrap_or_else(|| "corridor_blocker".to_string());
    cooks[c_idx].last_blocker = Some(blocker_id.clone());

    let kind = if layout.doors.iter().any(|d| d.door_id == blocker_id) {
        ConflictEventKind::DoorSwingBlocked
    } else if attached.is_some() {
        ConflictEventKind::RackTurningYield
    } else {
        ConflictEventKind::AisleYield
    };
    tick_conflicts.push((
        OpenConflictKey {
            kind,
            actor_id: layout.cooks[c_idx].cook_id.clone(),
            blocker_id: blocker_id.clone(),
        },
        cooks[c_idx].pos,
    ));

    if pass_side_on(c_idx, travel_u, final_goal, layout, cooks, nav) {
        return;
    }

    // After 2 blocked ticks, back up cleanly away from the blockage (e.g. out of a narrow chute
    // or open door extraction zone) so higher-priority cooks & doors can complete without deadlock!
    // Free-walking cooks also immediately re-plan around parked speed racks or blocked exits.
    if cooks[c_idx].blocked_ticks >= 2 {
        cooks[c_idx].retreat_dir = travel_u.scale(-1.0);
        cooks[c_idx].retreat_ticks_remaining = if attached.is_some() { 8 } else { 4 };
        if attached.is_none() {
            replan_around_dynamic_blockers(
                c_idx, cur_ref, final_goal, attached, layout, cooks, racks, doors, nav,
            );
        }
    }

    // After 8 blocked ticks, re-plan around congested dynamic obstacles/open doors via A*
    // in case an alternate corridor around an island is open!
    if cooks[c_idx].blocked_ticks >= 8 && cooks[c_idx].blocked_ticks % 8 == 0 {
        replan_around_dynamic_blockers(
            c_idx, cur_ref, final_goal, attached, layout, cooks, racks, doors, nav,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn replan_around_dynamic_blockers(
    c_idx: usize,
    cur_ref: Vec2,
    final_goal: Vec2,
    attached: Option<usize>,
    layout: &KitchenLayout,
    cooks: &mut [CookState],
    racks: &[RackState],
    doors: &[DoorState],
    nav: &NavGrid,
) {
    let cook_spec = &layout.cooks[c_idx];
    let mut soft_blockers = Vec::new();
    for (j, other) in cooks.iter().enumerate() {
        if j != c_idx {
            soft_blockers.push((other.pos, layout.cooks[j].radius_m + 0.20));
        }
    }
    for (r_idx, rack) in racks.iter().enumerate() {
        if attached != Some(r_idx) {
            let robb = layout.racks[r_idx].obb_at(rack.pos, rack.theta_rad);
            soft_blockers.push((rack.pos, robb.circumradius() + 0.12));
        }
    }
    for (d_idx, d) in doors.iter().enumerate() {
        if d.u > 0.05 {
            let p = layout.doors[d_idx].geometry.panel_obb_at(d.u);
            soft_blockers.push((p.center, p.circumradius() + 0.15));
        }
    }
    let clear_r = attached.map_or(cook_spec.radius_m + 0.005, |r_idx| {
        0.5 * layout.racks[r_idx].width_m + 0.005
    });
    cooks[c_idx].waypoints = nav.plan_waypoints(
        cur_ref,
        final_goal,
        attached.is_some(),
        clear_r,
        layout,
        &soft_blockers,
    );
    cooks[c_idx].wp_index = 0;
    cooks[c_idx].best_wp_dist_m = f64::INFINITY;
}

#[allow(clippy::too_many_arguments)]
fn score_candidate_pose(
    c_idx: usize,
    cur_ref: Vec2,
    target_wp: Vec2,
    cand_c: Vec2,
    cand_r: Option<(usize, Obb2D, Obb2D)>,
    cand_th: f64,
    cand_travel_u: Vec2,
    deg_pen: f64,
    away_perp: Option<Vec2>,
    layout: &KitchenLayout,
    cooks: &[CookState],
    racks: &[RackState],
    doors: &[DoorState],
) -> f64 {
    let next_ref = cand_r.map_or(cand_c, |(_, _, r1)| r1.center);
    let rem_dist = next_ref.distance_to(target_wp);
    let fwd = rem_dist.clamp(0.20, if cand_r.is_some() { 1.80 } else { 1.25 });

    let look_ok = if let Some((r_idx, _, r1_obb)) = cand_r {
        let rspec = &layout.racks[r_idx];
        let s_rpos = r1_obb.center.add(cand_travel_u.scale(fwd));
        let s_robb = rspec.obb_at(s_rpos, cand_th);
        let s_cpos = cook_pos_behind_rack(
            s_rpos,
            cand_th,
            0.5 * rspec.length_m,
            layout.cooks[c_idx].radius_m,
        );
        check_candidate_move_detailed(
            c_idx,
            cand_c,
            s_cpos,
            Some((r_idx, r1_obb, s_robb)),
            layout,
            cooks,
            racks,
            doors,
            0.0,
            true,
        )
        .is_none()
    } else {
        let s_cpos = cand_c.add(cand_travel_u.scale(fwd));
        check_candidate_move_detailed(
            c_idx, cand_c, s_cpos, None, layout, cooks, racks, doors, 0.0, true,
        )
        .is_none()
    };

    let progress = cur_ref.distance_to(target_wp) - rem_dist;
    let lat_bonus = match (away_perp, look_ok) {
        (Some(perp), false) => 1.6 * next_ref.sub(cur_ref).dot(perp),
        _ => 0.0,
    };
    2.0 * progress + if look_ok { 1.50 } else { 0.0 } + lat_bonus - 0.001 * deg_pen
}

/// Propose the next `(cook_pos, Option<(rack_idx, rack_obb_start, rack_obb_end)>, new_theta)`
/// respecting finite turning rates and non-holonomic speed-rack caster turning radius `R_min`.
#[allow(clippy::too_many_arguments)]
fn propose_pose(
    c_idx: usize,
    attached: Option<usize>,
    desired_ang: f64,
    step_len: f64,
    dt: f64,
    layout: &KitchenLayout,
    cooks: &[CookState],
    racks: &[RackState],
    reversing: bool,
) -> Option<(Vec2, Option<(usize, Obb2D, Obb2D)>, f64)> {
    let cook_spec = &layout.cooks[c_idx];
    if let Some(r_idx) = attached {
        let rspec = &layout.racks[r_idx];
        let r0_pos = racks[r_idx].pos;
        let r0_th = racks[r_idx].theta_rad;
        let r0_obb = rspec.obb_at(r0_pos, r0_th);

        if reversing {
            // Translate rack cleanly along the retreat axis without rotating it in a narrow aisle.
            let rev_vec = Vec2::unit_from_angle(desired_ang);
            let r1_pos = r0_pos.add(rev_vec.scale(step_len));
            let c1_pos =
                cook_pos_behind_rack(r1_pos, r0_th, 0.5 * rspec.length_m, cook_spec.radius_m);
            let r1_obb = rspec.obb_at(r1_pos, r0_th);
            return Some((c1_pos, Some((r_idx, r0_obb, r1_obb)), r0_th));
        }

        // Non-holonomic caster turning constraint: |dtheta| <= max(ds / R_min, caster_pivot_rate * dt).
        let delta_th = shortest_angle_delta(r0_th, desired_ang);
        let max_dtheta_arc = (step_len / rspec.min_turn_radius_m).max(0.25 * dt);
        let max_dtheta = max_dtheta_arc.min(cook_spec.max_turn_rate_rad_s * dt);
        let applied_dtheta = delta_th.clamp(-max_dtheta, max_dtheta);
        let r1_th = wrap_angle_rad(r0_th + applied_dtheta);

        // If sharply misaligned with target, turn in place / slow arc while obeying R_min.
        let eff_step = if delta_th.abs() > 0.75 {
            step_len * 0.35
        } else {
            step_len
        };
        let mid_th = wrap_angle_rad(r0_th + 0.5 * applied_dtheta);
        let r1_pos = r0_pos.add(Vec2::unit_from_angle(mid_th).scale(eff_step));
        let c1_pos = cook_pos_behind_rack(r1_pos, r1_th, 0.5 * rspec.length_m, cook_spec.radius_m);
        let r1_obb = rspec.obb_at(r1_pos, r1_th);

        // Ensure rack-cook geometric link stays valid.
        let _ = rack_pos_ahead_of_cook(c1_pos, r1_th, 0.5 * rspec.length_m, cook_spec.radius_m);
        Some((c1_pos, Some((r_idx, r0_obb, r1_obb)), r1_th))
    } else {
        let delta_th = shortest_angle_delta(cooks[c_idx].theta_rad, desired_ang);
        let max_dth = cook_spec.max_turn_rate_rad_s * dt;
        let new_th = wrap_angle_rad(cooks[c_idx].theta_rad + delta_th.clamp(-max_dth, max_dth));
        let move_dir = Vec2::unit_from_angle(desired_ang);
        let c1_pos = cooks[c_idx].pos.add(move_dir.scale(step_len));
        Some((c1_pos, None, new_th))
    }
}

/// How near its service point somebody has arrived at a station [m]: beside whoever already works
/// there, else at the point itself.
fn arrival_reach_m(active_there: usize, attached_rack: Option<usize>) -> f64 {
    match (active_there, attached_rack) {
        (0, _) => WAYPOINT_REACH_M + 0.05,
        (_, Some(_)) => 1.15,
        (_, None) => 0.85,
    }
}

/// Somebody who waits or has nothing to do makes room for a person who passes side-on: one step
/// across their way, towards the counter on this side, or off the place they are heading for.
/// Returns whether a step was taken.
fn make_room(
    c_idx: usize,
    dt: f64,
    layout: &KitchenLayout,
    cooks: &mut [CookState],
    racks: &[RackState],
    doors: &[DoorState],
) -> bool {
    let from = cooks[c_idx].pos;
    let Some(passer) = cooks.iter().find(|other| other.passes.contains(&c_idx)) else {
        return false;
    };
    if cooks[c_idx].attached_rack.is_some() {
        return false;
    }
    let way = passer
        .waypoints
        .get(passer.wp_index)
        .and_then(|point| point.sub(passer.pos).normalized())
        .unwrap_or_else(|| Vec2::unit_from_angle(passer.theta_rad));
    let across = way.perp_ccw();
    let beside_m = from.sub(passer.pos).dot(across);
    let square_m = 2.0 * layout.cooks[c_idx].radius_m;
    let on_their_place = passer
        .waypoints
        .last()
        .copied()
        .filter(|place| place.distance_to(from) < square_m);
    let ways = if let Some(place) = on_their_place {
        // Along the aisle, whichever way leads farther off.
        let mut ways = [way, way.scale(-1.0), across, across.scale(-1.0)];
        ways.sort_by(|a, b| from.sub(place).dot(*b).total_cmp(&from.sub(place).dot(*a)));
        ways.to_vec()
    } else if beside_m.abs() <= SIDE_ON_M + 0.05 {
        vec![if beside_m < 0.0 {
            across.scale(-1.0)
        } else {
            across
        }]
    } else {
        return false;
    };
    let longest_m = SIDE_ON_PACE * layout.cooks[c_idx].max_speed_m_s * dt;
    for way in ways {
        for share in [1.0, 0.5, 0.25] {
            let to = from.add(way.scale(share * longest_m));
            if check_candidate_move(c_idx, from, to, None, layout, cooks, racks, doors, 0.0)
                .is_none()
            {
                cooks[c_idx].total_distance_m += share * longest_m;
                cooks[c_idx].speed_m_s = share * longest_m / dt;
                cooks[c_idx].pos = to;
                return true;
            }
        }
    }
    false
}

/// Somebody who waits or has nothing to do leaves the doorway another cook uses: one step towards
/// the nearest free floor outside its swing and its extraction apron. Without this the person at the
/// open door and the next one in the queue hold each other up for ever.
///
/// Returns whether a step was taken.
fn step_out_of_doorway(
    c_idx: usize,
    dt: f64,
    layout: &KitchenLayout,
    nav: &NavGrid,
    cooks: &mut [CookState],
    racks: &mut [RackState],
    doors: &[DoorState],
) -> bool {
    let radius_m = layout.cooks[c_idx].radius_m;
    let from = cooks[c_idx].pos;
    let rack = cooks[c_idx].attached_rack;
    let rack_moved = |shift: Vec2| {
        rack.map(|r_idx| {
            let state = &racks[r_idx];
            layout.racks[r_idx].obb_at(state.pos.add(shift), state.theta_rad)
        })
    };
    let in_the_way = |shift: Vec2| {
        let (body, rack) = (from.add(shift), rack_moved(shift));
        doors.iter().zip(&layout.doors).any(|(state, spec)| {
            if state.owner_cook.is_none_or(|owner| owner == c_idx) {
                return false;
            }
            let geometry = &spec.geometry;
            let apron = door_extraction_apron_obb(geometry);
            circle_vs_obb_penetration(body, radius_m, apron) > 0.0
                || geometry.circle_vs_swept_arc_penetration(body, radius_m, 0.0, 1.0) > 0.0
                || rack.is_some_and(|rack| {
                    obb_vs_obb_penetration(rack, apron) > 0.0
                        || geometry.obb_vs_swept_arc_penetration(rack, 0.0, 1.0) > 0.0
                })
        })
    };
    if !in_the_way(Vec2::new(0.0, 0.0)) {
        return false;
    }
    let step_m = (0.75 * layout.cooks[c_idx].max_speed_m_s * dt).min(0.24);
    for ring in 1..=20_u32 {
        for way in 0..16_u32 {
            let away_m = 0.1 * f64::from(ring);
            let way = Vec2::unit_from_angle(f64::from(way) * core::f64::consts::FRAC_PI_8);
            let there = way.scale(away_m);
            let rack_move = |shift: Vec2| {
                let now = rack_moved(Vec2::new(0.0, 0.0))?;
                Some((rack?, now, rack_moved(shift)?))
            };
            if in_the_way(there)
                || !nav.is_walkable_pos(from.add(there), false)
                || check_candidate_move(
                    c_idx,
                    from,
                    from.add(there),
                    rack_move(there),
                    layout,
                    cooks,
                    racks,
                    doors,
                    0.0,
                )
                .is_some()
            {
                continue;
            }
            let step = way.scale(step_m.min(away_m));
            cooks[c_idx].total_distance_m += step.norm();
            cooks[c_idx].speed_m_s = step.norm() / dt;
            cooks[c_idx].pos = from.add(step);
            if let Some(r_idx) = rack {
                racks[r_idx].pos = racks[r_idx].pos.add(step);
            }
            return true;
        }
    }
    false
}

/// When an idle cook (optionally holding a parked speed rack) is standing in the
/// path of an approaching active mobile cook ("Behind!"), take a single swept-
/// collision-free courtesy step or 4-swivel-caster rack tuck perpendicular to the
/// approaching cook's travel line until lateral clearance is restored.
#[allow(clippy::too_many_arguments)]
fn step_idle_courtesy_yield(
    c_idx: usize,
    dt: f64,
    layout: &KitchenLayout,
    nav: &NavGrid,
    cooks: &mut [CookState],
    racks: &mut [RackState],
    doors: &[DoorState],
) {
    cooks[c_idx].speed_m_s = 0.0;
    let attached = cooks[c_idx].attached_rack;
    let my_pos = cooks[c_idx].pos;
    let my_rack_pos = attached.map(|r| racks[r].pos);

    let line_metrics = |p: Vec2, origin: Vec2, u: Vec2| -> (f64, f64) {
        let rel = p.sub(origin);
        let along = rel.dot(u);
        let perp_vec = rel.sub(u.scale(along));
        (along, perp_vec.norm())
    };

    // Find the closest approaching active mobile cook whose path passes near us.
    let mut threat: Option<(f64, Vec2, Vec2)> = None;
    for (o_idx, other) in cooks.iter().enumerate() {
        if o_idx == c_idx {
            continue;
        }
        if !matches!(
            other.phase,
            CookPhase::TransitToStation { .. } | CookPhase::FetchRack { .. }
        ) {
            continue;
        }
        let o_ref = other.attached_rack.map_or(other.pos, |r| racks[r].pos);
        let d_min = my_rack_pos
            .map_or(my_pos.distance_to(o_ref), |rp| {
                my_pos.distance_to(o_ref).min(rp.distance_to(o_ref))
            });
        if d_min > 2.4 {
            continue;
        }
        let u = other
            .waypoints
            .get(other.wp_index)
            .and_then(|wp| wp.sub(o_ref).normalized())
            .unwrap_or_else(|| Vec2::unit_from_angle(other.theta_rad));
        let (c_along, c_perp) = line_metrics(my_pos, o_ref, u);
        let (r_along, r_perp) =
            my_rack_pos.map_or((c_along, c_perp), |rp| line_metrics(rp, o_ref, u));
        let ahead = c_along > -0.35 || r_along > -0.35;
        let in_corridor = c_perp < 0.72 || (attached.is_some() && r_perp < 0.85);
        if ahead && in_corridor && threat.is_none_or(|(best_d, _, _)| d_min < best_d) {
            threat = Some((d_min, o_ref, u));
        }
    }

    let Some((_, o_ref, u)) = threat else {
        return;
    };

    let cur_min_perp = my_rack_pos.map_or_else(
        || line_metrics(my_pos, o_ref, u).1,
        |rp| {
            line_metrics(my_pos, o_ref, u)
                .1
                .min(line_metrics(rp, o_ref, u).1)
        },
    );
    let cur_min_dist = my_rack_pos.map_or_else(
        || my_pos.distance_to(o_ref),
        |rp| my_pos.distance_to(o_ref).min(rp.distance_to(o_ref)),
    );

    let step_len = (0.75 * layout.cooks[c_idx].max_speed_m_s * dt).min(0.24);
    let base_ang = det::atan2(u.y, u.x);
    let mut candidate_angles = [0.0_f64; 12];
    for k in 0..8 {
        candidate_angles[k] = wrap_angle_rad(base_ang + (k as f64) * core::f64::consts::FRAC_PI_4);
    }
    candidate_angles[8] = 0.0;
    candidate_angles[9] = core::f64::consts::FRAC_PI_2;
    candidate_angles[10] = core::f64::consts::PI;
    candidate_angles[11] = -core::f64::consts::FRAC_PI_2;

    let mut best: Option<(f64, Vec2, Option<(usize, Obb2D, Obb2D)>, f64)> = None;
    for &ang in &candidate_angles {
        let Some((c1, rack_move, new_th)) = propose_pose(
            c_idx, attached, ang, step_len, dt, layout, cooks, racks, true,
        ) else {
            continue;
        };
        if check_candidate_move(
            c_idx, my_pos, c1, rack_move, layout, cooks, racks, doors, 0.0,
        )
        .is_some()
        {
            continue;
        }
        if !nav.is_walkable_pos(c1, false)
            || rack_move.is_some_and(|(_, _, r1)| !nav.is_walkable_pos(r1.center, true))
        {
            continue;
        }
        let cand_min_perp = rack_move.map_or_else(
            || line_metrics(c1, o_ref, u).1,
            |(_, _, r1)| {
                line_metrics(c1, o_ref, u)
                    .1
                    .min(line_metrics(r1.center, o_ref, u).1)
            },
        );
        let cand_min_dist = rack_move.map_or_else(
            || c1.distance_to(o_ref),
            |(_, _, r1)| c1.distance_to(o_ref).min(r1.center.distance_to(o_ref)),
        );
        let d_perp = cand_min_perp - cur_min_perp;
        let d_dist = cand_min_dist - cur_min_dist;
        // Strictly require real perpendicular clearance gain (never drift longitudinally
        // down a tight 36" corridor where lateral tuck room does not physically exist).
        if d_perp < 0.04 {
            continue;
        }
        let score = 2.5 * d_perp + 0.1 * d_dist;
        if best.is_none_or(|(bs, _, _, _)| score > bs) {
            best = Some((score, c1, rack_move, new_th));
        }
    }

    if let Some((_, c1, rack_move, new_th)) = best {
        let travel = my_pos.distance_to(c1);
        cooks[c_idx].total_distance_m += travel;
        cooks[c_idx].speed_m_s = travel / dt;
        cooks[c_idx].pos = c1;
        cooks[c_idx].theta_rad = new_th;
        if let Some((r_idx, _, r1_obb)) = rack_move {
            racks[r_idx].pos = r1_obb.center;
            racks[r_idx].theta_rad = r1_obb.theta_rad;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn try_apply_steering_step(
    c_idx: usize,
    attached: Option<usize>,
    desired_ang: f64,
    step_len: f64,
    dt: f64,
    layout: &KitchenLayout,
    cooks: &mut [CookState],
    racks: &mut [RackState],
    doors: &[DoorState],
    reversing: bool,
) -> bool {
    let Some((c1, rack_move, new_th)) = propose_pose(
        c_idx,
        attached,
        desired_ang,
        step_len,
        dt,
        layout,
        cooks,
        racks,
        reversing,
    ) else {
        return false;
    };
    if check_candidate_move(
        c_idx,
        cooks[c_idx].pos,
        c1,
        rack_move,
        layout,
        cooks,
        racks,
        doors,
        0.0,
    )
    .is_some()
    {
        return false;
    }

    let travel = cooks[c_idx].pos.distance_to(c1);
    let ang_change = shortest_angle_delta(cooks[c_idx].theta_rad, new_th).abs();
    if ang_change >= 0.45 && travel < 0.15 {
        cooks[c_idx].pivot_count += 1;
    }
    cooks[c_idx].total_distance_m += travel;
    cooks[c_idx].speed_m_s = travel / dt;
    cooks[c_idx].pos = c1;
    cooks[c_idx].theta_rad = new_th;
    if let Some((r_idx, _, r1_obb)) = rack_move {
        racks[r_idx].pos = r1_obb.center;
        racks[r_idx].theta_rad = r1_obb.theta_rad;
    }
    true
}

fn build_replay_frame(
    t_ms: u64,
    layout: &KitchenLayout,
    cooks: &[CookState],
    racks: &[RackState],
    doors: &[DoorState],
) -> ReplayFrameV1 {
    let actors = cooks
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let active_task_id = active_task_of(c.phase).map_or_else(
                || "idle".to_string(),
                |t_idx| layout.tasks[t_idx].task_id.clone(),
            );
            let carry_kg =
                active_task_of(c.phase).map_or(0.0, |t_idx| layout.tasks[t_idx].carrying_mass_kg);
            ReplayActorSample {
                actor_id: layout.cooks[i].cook_id.clone(),
                x_mm: (c.pos.x * 1000.0).round() as i32,
                y_mm: (c.pos.y * 1000.0).round() as i32,
                theta_mrad: (c.theta_rad * 1000.0).round() as i32,
                active_task_id,
                carrying_kg_x10: (carry_kg * 10.0).round() as i64,
                lumbar_torque_nm_x10: (c.lumbar_torque_nm * 10.0).round() as i64,
                yielding: c.yielding,
            }
        })
        .collect();

    let rack_samples = racks
        .iter()
        .enumerate()
        .map(|(i, r)| ReplayRackSample {
            rack_id: layout.racks[i].rack_id.clone(),
            x_mm: (r.pos.x * 1000.0).round() as i32,
            y_mm: (r.pos.y * 1000.0).round() as i32,
            theta_mrad: (r.theta_rad * 1000.0).round() as i32,
            pan_count: layout.racks[i].pan_count,
        })
        .collect();

    let door_samples = doors
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let spec = &layout.doors[i];
            let angle = spec.geometry.angle_at(d.u);
            ReplayDoorSample {
                door_id: spec.door_id.clone(),
                kind: spec.kind.wire_name().to_string(),
                u_milli: (d.u.clamp(0.0, 1.0) * 1000.0).round() as u16,
                angle_mrad: (angle * 1000.0).round() as i32,
                infiltration_w: d.last_infiltration_w.round() as i64,
            }
        })
        .collect();

    let mut thermal_zones = vec![ReplayThermalZoneSample {
        zone_id: "kitchen-ambient".to_string(),
        temp_deci_c: ((layout.ambient_temp_k - 273.15) * 10.0).round() as i32,
        band: if layout.ambient_temp_k >= 305.0 {
            "hot".to_string()
        } else if layout.ambient_temp_k >= 299.0 {
            "warm".to_string()
        } else {
            "nominal".to_string()
        },
    }];
    for (i, spec) in layout.doors.iter().enumerate() {
        // Reflect instantaneous infiltration heat stress on the zone scalar band.
        let d = &doors[i];
        let drift_c = if spec.enclosure_temp_k < 285.0 {
            (d.infiltration_energy_j / 250_000.0).min(8.0)
        } else {
            -(d.infiltration_energy_j / 400_000.0).min(25.0)
        };
        let eff_c = (spec.enclosure_temp_k - 273.15) + drift_c;
        let band = if spec.enclosure_temp_k < 285.0 {
            if eff_c > 5.0 {
                "cold_excursion"
            } else {
                "nominal"
            }
        } else if eff_c > 120.0 {
            "hot"
        } else {
            "warm"
        };
        thermal_zones.push(ReplayThermalZoneSample {
            zone_id: spec.fixture_id.clone(),
            temp_deci_c: (eff_c * 10.0).round() as i32,
            band: band.to_string(),
        });
    }

    ReplayFrameV1 {
        t_ms,
        actors,
        racks: rack_samples,
        doors: door_samples,
        thermal_zones,
    }
}
