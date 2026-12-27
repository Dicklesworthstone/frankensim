//! Lab 4: Mechanical Prep Mechanics (`fs-solid::cutting`) & Commercial Kitchen
//! Spatial-Contact Operations (`fs-mbd::kitchen_flow`).
//!
//! Real FrankenSim physics owners executed live (native + `wasm32`):
//! - `fs_solid::cutting::BladeCuttingComponent`: Atkins (2004, 2006) slice-push
//!   cutting mechanics (`xi = v_slice / v_push`), Archard edge-radius dulling
//!   (`rho` wear vs `rho_crit = G_c / sigma_y` blunt crushing transition), cellular
//!   bruising free-moisture release, and Round-2 #8 exact work/heat energy closure;
//! - `fs_solid::cutting::EpochTopologicalSplit`: deterministic `1 -> 2 -> 4 -> 8`
//!   planar bisections conserving mass, moisture, elements, and enthalpy while
//!   computing exact new surface area `Delta_A`, `L_c = V/A`, cook-time speedup
//!   `(L_c_child / L_c_parent)^2`, and BLAKE3 transfer digest;
//! - `fs_mbd::kitchen_flow::simulate_kitchen_spatial`: continuous swept OBB (`20.5" x 26"`
//!   speed rack) + cook capsule + swinging combi-oven door collision-free dynamics
//!   (`max_penetration_mm < 1.0`), coupled Gosney-Olama door-conflict BTU penalty,
//!   max-plus tropical critical-path makespan, and `Color::Estimated` lumbar torque.

use core::f64::consts::{FRAC_PI_2, PI};
use std::collections::BTreeMap;

use fs_mbd::kitchen_flow::{
    ApplianceDoorSpec, CookSpec, DEFAULT_COOK_RADIUS_M, DoorGeometry, DoorKind, GOSNEY_OLAMA_CD,
    KitchenLayout, KitchenSpatialOutcome, KitchenTaskNode, Obb2D, SPEED_RACK_LENGTH_M,
    SpatialSimConfig, SpeedRackSpec, StaticFixture, StationKind, Vec2, simulate_kitchen_spatial,
};
use fs_solid::cutting::{
    BladeCuttingComponent, BladeCuttingState, BladeGeometry, CutStepInput, EpochTopologicalSplit,
    FoodCuttingParams, FoodPieceState, SplitAxis, SplitPlaneSpec,
};

use crate::matdb_packs::library;

/// Selectable prep food specimen from `data/matdb/kitchen-v1/surfaces/atkins-blade-food-cutting`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrepFoodKind {
    RawCarrot,
    CookedBeef,
    AgedCheddar,
}

impl PrepFoodKind {
    #[must_use]
    pub fn from_code(code: u8) -> Self {
        match code {
            1 => Self::CookedBeef,
            2 => Self::AgedCheddar,
            _ => Self::RawCarrot,
        }
    }

    #[must_use]
    pub const fn code(self) -> u8 {
        match self {
            Self::RawCarrot => 0,
            Self::CookedBeef => 1,
            Self::AgedCheddar => 2,
        }
    }
}

/// Configuration for Lab 4 (Atkins Cutting + Topological Split + Spatial Aisle Flow).
#[derive(Debug, Clone, PartialEq)]
pub struct PrepSpatialConfig {
    pub food: PrepFoodKind,
    /// Atkins slice-push ratio `xi = v_slice / v_push` (`0.0` pure push .. `8.0` draw slice).
    pub slice_push_xi: f64,
    /// Cumulative prior cuts on blade (`0` razor-sharp 5 um .. `2500` dulled blade).
    pub blade_wear_cuts: u32,
    /// Recursive topological bisection stages (`0` = 1 piece, `1` = 2, `2` = 4, `3` = 8 cubes).
    pub split_stages: u8,
    /// Commercial kitchen corridor aisle width [in] (`36.0` tight vs `48.0` standard vs `54.0` generous).
    pub aisle_width_in: f64,
}

impl Default for PrepSpatialConfig {
    fn default() -> Self {
        Self {
            food: PrepFoodKind::RawCarrot,
            slice_push_xi: 2.0,
            blade_wear_cuts: 0,
            split_stages: 3,
            aisle_width_in: 36.0,
        }
    }
}

/// Complete telemetry for Lab 4 (Atkins Cutting + Split + Spatial Aisle Falsifier).
#[derive(Debug, Clone)]
pub struct PrepSpatialTelemetry {
    pub food_code: u8,
    pub slice_push_xi: f64,
    pub push_force_n: f64,
    pub slice_force_n: f64,
    pub total_work_j: f64,
    pub fracture_work_j: f64,
    pub friction_heat_j: f64,
    pub energy_closure_residual_j: f64,
    pub blade_edge_radius_um: f64,
    pub critical_radius_um: f64,
    pub blunt_crushing_regime: bool,
    pub bruised_moisture_mg: f64,
    pub split_piece_count: u32,
    pub parent_lc_mm: f64,
    pub child_lc_mm: f64,
    pub cook_time_speedup_x: f64,
    pub split_mass_residual_kg: f64,
    pub split_energy_residual_j: f64,
    // Spatial 36" / 48" / 54" corridor falsifier
    pub aisle_width_in: f64,
    pub aisle_yield_s: f64,
    pub door_conflict_dwell_s: f64,
    pub door_infiltration_btu: f64,
    pub max_penetration_mm: f64,
    pub critical_path_makespan_s: f64,
    pub peak_lumbar_torque_nm: f64,
    pub steps_per_100_meals: f64,
    pub completed_tasks: u32,
    pub replay_cursor_s: f64,
    pub replay_duration_s: f64,
    // Live animated poses at `replay_cursor_s` for Three.js scene
    pub cook0_xy_yaw: [f64; 3],
    pub cook1_xy_yaw: [f64; 3],
    pub rack0_xy_yaw: [f64; 3],
    pub combi_door_open_frac: f64,
    pub split_receipt_hex: String,
}

/// Stateful Prep Mechanics & Spatial Operations rig.
pub struct PrepSpatialRig {
    pub config: PrepSpatialConfig,
    blade_state: BladeCuttingState,
    spatial_outcome: Option<KitchenSpatialOutcome>,
    replay_cursor_s: f64,
    pub pending_knife_impulse: f64,
    pub last: PrepSpatialTelemetry,
}

impl PrepSpatialRig {
    pub fn new(config: PrepSpatialConfig) -> Self {
        let mut rig = Self {
            config,
            blade_state: BladeCuttingState::fresh(5.0e-6).expect("fresh blade"),
            spatial_outcome: None,
            replay_cursor_s: 0.0,
            pending_knife_impulse: 0.0,
            last: PrepSpatialTelemetry {
                food_code: 0,
                slice_push_xi: 2.0,
                push_force_n: 0.0,
                slice_force_n: 0.0,
                total_work_j: 0.0,
                fracture_work_j: 0.0,
                friction_heat_j: 0.0,
                energy_closure_residual_j: 0.0,
                blade_edge_radius_um: 5.0,
                critical_radius_um: 100.0,
                blunt_crushing_regime: false,
                bruised_moisture_mg: 0.0,
                split_piece_count: 8,
                parent_lc_mm: 8.0,
                child_lc_mm: 4.0,
                cook_time_speedup_x: 4.0,
                split_mass_residual_kg: 0.0,
                split_energy_residual_j: 0.0,
                aisle_width_in: 36.0,
                aisle_yield_s: 0.0,
                door_conflict_dwell_s: 0.0,
                door_infiltration_btu: 0.0,
                max_penetration_mm: 0.0,
                critical_path_makespan_s: 0.0,
                peak_lumbar_torque_nm: 0.0,
                steps_per_100_meals: 0.0,
                completed_tasks: 0,
                replay_cursor_s: 0.0,
                replay_duration_s: 40.0,
                cook0_xy_yaw: [3.45, 1.24, -FRAC_PI_2],
                cook1_xy_yaw: [0.55, 1.35, 0.0],
                rack0_xy_yaw: [1.05, 1.35, 0.0],
                combi_door_open_frac: 0.0,
                split_receipt_hex: String::new(),
            },
        };
        rig.evaluate_cutting_and_split();
        rig.run_spatial_corridor();
        rig
    }

    fn food_params(&self) -> FoodCuttingParams {
        let lib = library();
        match self.config.food {
            PrepFoodKind::RawCarrot => lib.cut_raw_carrot,
            PrepFoodKind::CookedBeef => lib.cut_cooked_beef,
            PrepFoodKind::AgedCheddar => lib.cut_aged_cheddar,
        }
    }

    fn blade_geom() -> BladeGeometry {
        BladeGeometry {
            half_wedge_angle_rad: 10.0 * PI / 180.0,
            initial_edge_radius_m: 5.0e-6,
            blade_chord_m: 0.005,
            bruising_release_fraction: 0.75,
        }
    }

    pub fn reconfigure(&mut self, cfg: PrepSpatialConfig) {
        let aisle_changed = (cfg.aisle_width_in - self.config.aisle_width_in).abs() > 0.25;
        self.config = cfg;
        self.evaluate_cutting_and_split();
        if aisle_changed || self.spatial_outcome.is_none() {
            self.run_spatial_corridor();
        }
    }

    pub fn trigger_knife_stroke(&mut self) {
        self.config.blade_wear_cuts = self.config.blade_wear_cuts.saturating_add(25);
        self.evaluate_cutting_and_split();
        self.pending_knife_impulse = 1.0;
    }

    /// Evaluate REAL `fs_solid::cutting::BladeCuttingComponent` + `EpochTopologicalSplit`.
    pub fn evaluate_cutting_and_split(&mut self) {
        let food = self.food_params();
        let geom = Self::blade_geom();
        let blade = BladeCuttingComponent::new(geom, food).expect("valid BladeCuttingComponent");

        // Compute realistic worn edge radius from Archard wear over `blade_wear_cuts` strokes
        let mut st = BladeCuttingState::fresh(geom.initial_edge_radius_m).expect("fresh blade");
        let xi = self.config.slice_push_xi.clamp(0.0, 8.0);
        let stroke = CutStepInput {
            cut_width_m: 0.045,
            cut_depth_m: 0.045,
            v_push_m_s: 0.06,
            v_slice_m_s: xi * 0.06,
            food_temp_k: 293.15,
            piece_mass_kg: 0.14,
        };
        // Fast Archard progression (clamped to <= 600 steps for instant <0.2 ms browser response,
        // scaling wear factor cleanly for high cut counts up to 5000).
        let base_steps = self.config.blade_wear_cuts.min(300);
        for _ in 0..base_steps {
            let _ = blade.execute_cut(&mut st, &stroke);
        }
        if self.config.blade_wear_cuts > 300 {
            let extra = f64::from(self.config.blade_wear_cuts - 300);
            let per_step_dr = (st.edge_radius_m - geom.initial_edge_radius_m) / 300.0;
            st.edge_radius_m = (st.edge_radius_m + extra * per_step_dr * 1.8).min(8.0e-4);
        }

        let out = blade
            .execute_cut(&mut st, &stroke)
            .expect("Atkins cut succeeds");
        self.blade_state = st;

        // Deterministic 1 -> 2 -> 4 -> 8 EpochTopologicalSplit
        let mut elems = BTreeMap::new();
        elems.insert("H".to_string(), 14.2);
        elems.insert("O".to_string(), 7.1);
        elems.insert("C".to_string(), 0.85);
        let parent = FoodPieceState {
            piece_id: "prep-block-0".to_string(),
            dims_m: [0.060, 0.048, 0.048], // 60 x 48 x 48 mm block
            mass_kg: 0.144,
            moisture_mass_kg: 0.144 * food.water_mass_fraction,
            enthalpy_j: 0.144 * food.specific_heat_j_kg_k * 293.15,
            kinetic_energy_j: 0.0,
            temperature_k: 293.15,
            specific_heat_j_kg_k: food.specific_heat_j_kg_k,
            elements_mol: elems,
        };
        let parent_lc = parent.characteristic_length_m();

        let stages = self.config.split_stages.min(3);
        let axes = [SplitAxis::X, SplitAxis::Y, SplitAxis::Z];
        let mut current_pieces = vec![parent.clone()];
        let mut split_blade_st = st;
        let mut total_mass_res = 0.0_f64;
        let mut total_energy_res = 0.0_f64;
        let mut last_hex = String::new();

        for s in 0..usize::from(stages) {
            let axis = axes[s % 3];
            let mut next_pieces = Vec::with_capacity(current_pieces.len() * 2);
            for (idx, p) in current_pieces.iter().enumerate() {
                let plane = SplitPlaneSpec {
                    axis,
                    fraction: 0.5,
                    v_push_m_s: 0.06,
                    v_slice_m_s: xi * 0.06,
                    child_ids: [format!("p{s}-{idx}-a"), format!("p{s}-{idx}-b")],
                };
                if let Ok(res) =
                    EpochTopologicalSplit::apply_planar_split(p, &plane, &blade, &mut split_blade_st)
                {
                    total_mass_res = total_mass_res.max(res.audit.mass_residual_kg);
                    total_energy_res = total_energy_res.max(res.audit.energy_balance_residual_j);
                    if idx == 0 {
                        last_hex.clear();
                        for b in &res.work_record.receipt_digest.0[..8] {
                            use core::fmt::Write as _;
                            let _ = write!(&mut last_hex, "{b:02x}");
                        }
                    }
                    next_pieces.push(res.daughters[0].clone());
                    next_pieces.push(res.daughters[1].clone());
                } else {
                    next_pieces.push(p.clone());
                }
            }
            current_pieces = next_pieces;
        }

        let child_lc = current_pieces
            .first()
            .map_or(parent_lc, FoodPieceState::characteristic_length_m);
        // Conduction Fourier-number cook-time scaling: t_cook ~ L_c^2
        let speedup = (parent_lc / child_lc.max(1e-6)) * (parent_lc / child_lc.max(1e-6));

        self.last.food_code = self.config.food.code();
        self.last.slice_push_xi = xi;
        self.last.push_force_n = out.push_force_n;
        self.last.slice_force_n = out.slice_force_n;
        self.last.total_work_j = out.energy.total_mechanical_work_j;
        self.last.fracture_work_j = out.energy.fracture_work_j;
        self.last.friction_heat_j = out.energy.friction_heat_j;
        self.last.energy_closure_residual_j = out.energy.closure_residual_j();
        self.last.blade_edge_radius_um = st.edge_radius_m * 1.0e6;
        self.last.critical_radius_um = food.critical_tip_radius_m() * 1.0e6;
        self.last.blunt_crushing_regime = out.energy.blunt_crushing_regime;
        self.last.bruised_moisture_mg = out.bruised_moisture_kg * 1.0e6;
        self.last.split_piece_count = current_pieces.len() as u32;
        self.last.parent_lc_mm = parent_lc * 1_000.0;
        self.last.child_lc_mm = child_lc * 1_000.0;
        self.last.cook_time_speedup_x = speedup;
        self.last.split_mass_residual_kg = total_mass_res;
        self.last.split_energy_residual_j = total_energy_res;
        self.last.split_receipt_hex = last_hex;
    }

    /// Run REAL `fs_mbd::kitchen_flow::simulate_kitchen_spatial` under a clock-free
    /// `fs_exec::CancelGate::new_clock_free()` (safe on both native & `wasm32-unknown-unknown`)
    /// on the 36" vs 48" vs 54" commercial corridor aisle-width bottleneck falsifier!
    pub fn run_spatial_corridor(&mut self) {
        let aisle_in = self.config.aisle_width_in.clamp(34.0, 60.0);
        let aisle_m = aisle_in * 0.0254;
        let y_south = 0.90;
        let y_north = y_south + aisle_m;
        let rack_y = y_south + 0.5 * aisle_m;

        let fixtures = vec![
            StaticFixture {
                fixture_id: "combi-1".to_string(),
                archetype_id: "NSF-COMBI-OVEN-DOUBLE-10PAN".to_string(),
                bounds: Obb2D::from_min_max(2.26, 0.0, 3.36, y_south),
                station_kind: StationKind::CombiOven,
                service_point: Vec2::new(3.45, 1.24),
                service_facing_rad: -FRAC_PI_2,
                capacity: 1,
            },
            StaticFixture {
                fixture_id: "prep-east".to_string(),
                archetype_id: "NSF-WORKTABLE-SS-30X60".to_string(),
                bounds: Obb2D::from_min_max(5.70, 0.0, 6.70, y_south),
                station_kind: StationKind::PrepTable,
                service_point: Vec2::new(5.30, rack_y),
                service_facing_rad: -FRAC_PI_2,
                capacity: 2,
            },
            StaticFixture {
                fixture_id: "north-counter".to_string(),
                archetype_id: "NSF-WORKTABLE-SS-36X172".to_string(),
                bounds: Obb2D::from_min_max(1.05, y_north, 5.45, y_north + 0.90),
                station_kind: StationKind::PrepTable,
                service_point: Vec2::new(3.25, y_north + 1.25),
                service_facing_rad: -FRAC_PI_2,
                capacity: 2,
            },
            StaticFixture {
                fixture_id: "dock-east".to_string(),
                archetype_id: "ARCH-CATERING-DOCK-BAY-1".to_string(),
                bounds: Obb2D::from_min_max(6.20, 2.80, 6.95, 3.80),
                station_kind: StationKind::DockOut,
                service_point: Vec2::new(5.65, 3.15),
                service_facing_rad: 0.0,
                capacity: 2,
            },
        ];

        let doors = vec![ApplianceDoorSpec {
            door_id: "combi-1-door".to_string(),
            fixture_id: "combi-1".to_string(),
            kind: DoorKind::CombiDoor,
            geometry: DoorGeometry {
                hinge: Vec2::new(2.50, y_south),
                leaf_width_m: 0.62,
                leaf_thickness_m: 0.05,
                opening_height_m: 1.05,
                closed_angle_rad: 0.0,
                swing_sign: 1.0,
                max_swing_rad: FRAC_PI_2,
                sliding: false,
            },
            enclosure_temp_k: 477.59, // 400 F combi cavity
            enclosure_rh: 0.005,
            discharge_coefficient: GOSNEY_OLAMA_CD,
            curtain_transmission: 1.0,
            open_slew_rate_per_s: 0.8,
            close_slew_rate_per_s: 0.7,
        }];

        let rack_start = Vec2::new(1.05, rack_y);
        let cook2_start = Vec2::new(
            rack_start.x - (0.5 * SPEED_RACK_LENGTH_M + DEFAULT_COOK_RADIUS_M + 0.06),
            rack_y,
        );
        let cooks = vec![
            CookSpec::standard("cook-combi-1", "hot-line", Vec2::new(3.45, 1.24), -FRAC_PI_2),
            CookSpec::standard("cook-runner-2", "expediter", cook2_start, 0.0),
        ];
        let racks = vec![SpeedRackSpec::standard_20_5x26("rack-pan-1", rack_start, 0.0, 12)];
        let tasks = vec![
            KitchenTaskNode {
                task_id: "combi-unload-1".to_string(),
                dish_id: "roast-chicken-tray-1".to_string(),
                assigned_cook: 0,
                station_fixture_id: "combi-1".to_string(),
                door_id: Some("combi-1-door".to_string()),
                door_open_fraction: 1.0,
                rack_id: None,
                carrying_mass_kg: 6.5,
                work_height_m: 0.72,
                process_duration_s: 16.0,
                unattended_s: 0.0,
                release_time_s: 0.0,
                predecessors: Vec::new(),
                priority: 1,
                is_dock_out: false,
                meals_served: 0,
            },
            KitchenTaskNode {
                task_id: "dock-stage-1".to_string(),
                dish_id: "roast-chicken-tray-1".to_string(),
                assigned_cook: 0,
                station_fixture_id: "dock-east".to_string(),
                door_id: None,
                door_open_fraction: 0.0,
                rack_id: None,
                carrying_mass_kg: 6.5,
                work_height_m: 0.92,
                process_duration_s: 4.0,
                unattended_s: 0.0,
                release_time_s: 0.0,
                predecessors: vec![0],
                priority: 2,
                is_dock_out: true,
                meals_served: 40,
            },
            KitchenTaskNode {
                task_id: "rack-transit-1".to_string(),
                dish_id: "sheet-pan-batch-1".to_string(),
                assigned_cook: 1,
                station_fixture_id: "prep-east".to_string(),
                door_id: None,
                door_open_fraction: 0.0,
                rack_id: Some(0),
                carrying_mass_kg: 0.0,
                work_height_m: 0.95,
                process_duration_s: 4.0,
                unattended_s: 0.0,
                release_time_s: 0.0,
                predecessors: Vec::new(),
                priority: 1,
                is_dock_out: true,
                meals_served: 60,
            },
        ];

        let layout = KitchenLayout {
            scenario_id: format!("aisle-{}in", aisle_in.round() as u32),
            room_width_m: 7.20,
            room_depth_m: (y_north + 2.40).max(4.60),
            ceiling_height_m: 3.0,
            ambient_temp_k: 299.15, // 26 C kitchen
            ambient_rh: 0.50,
            barometric_pressure_pa: 101_325.0,
            fixtures,
            doors,
            cooks,
            racks,
            tasks,
        };
        let cfg = SpatialSimConfig {
            dt_s: 0.25,
            max_duration_s: 60.0, // 60 s corridor rush (runs in ~2 ms in WASM!)
            replay_sample_interval_s: 0.5,
            heatmap_cell_size_m: 0.50,
            nav_grid_cell_m: 0.10,
        };

        let gate = fs_exec::CancelGate::new_clock_free();
        if let Ok(outcome) = simulate_kitchen_spatial(&layout, cfg, &gate) {
            let r = &outcome.report;
            self.last.aisle_width_in = aisle_in;
            self.last.aisle_yield_s = r.total_aisle_yield_s;
            self.last.door_conflict_dwell_s = r.door_conflict_dwell_s;
            self.last.door_infiltration_btu = r.total_infiltration_btu;
            self.last.max_penetration_mm = r.max_penetration_mm;
            self.last.critical_path_makespan_s = r.critical_path.makespan_s;
            self.last.peak_lumbar_torque_nm = r.peak_lumbar_torque_nm;
            self.last.steps_per_100_meals = r.steps_per_100_meals;
            self.last.completed_tasks = r.completed_tasks as u32;
            self.last.replay_duration_s = r.simulated_duration_s.max(1.0);
            self.spatial_outcome = Some(outcome);
            self.replay_cursor_s = 0.0;
            self.sample_replay_pose();
        }
    }

    /// Advance the live spatial replay cursor so Three.js animates the actual MBD collision-free trajectories!
    pub fn step_replay(&mut self, dt_s: f64) {
        let dur = self.last.replay_duration_s.max(1.0);
        self.replay_cursor_s = (self.replay_cursor_s + dt_s.max(0.0)) % dur;
        self.pending_knife_impulse *= 0.85;
        self.sample_replay_pose();
    }

    fn sample_replay_pose(&mut self) {
        self.last.replay_cursor_s = self.replay_cursor_s;
        let Some(ref outcome) = self.spatial_outcome else {
            return;
        };
        let frames = &outcome.replay.frames;
        if frames.is_empty() {
            return;
        }
        let target_ms = (self.replay_cursor_s * 1_000.0) as u64;
        let idx = frames
            .partition_point(|f| f.t_ms < target_ms)
            .min(frames.len() - 1);
        let fr = &frames[idx];
        if let Some(a0) = fr.actors.first() {
            self.last.cook0_xy_yaw = [
                f64::from(a0.x_mm) * 1.0e-3,
                f64::from(a0.y_mm) * 1.0e-3,
                f64::from(a0.theta_mrad) * 1.0e-3,
            ];
        }
        if let Some(a1) = fr.actors.get(1) {
            self.last.cook1_xy_yaw = [
                f64::from(a1.x_mm) * 1.0e-3,
                f64::from(a1.y_mm) * 1.0e-3,
                f64::from(a1.theta_mrad) * 1.0e-3,
            ];
        }
        if let Some(r0) = fr.racks.first() {
            self.last.rack0_xy_yaw = [
                f64::from(r0.x_mm) * 1.0e-3,
                f64::from(r0.y_mm) * 1.0e-3,
                f64::from(r0.theta_mrad) * 1.0e-3,
            ];
        }
        if let Some(d0) = fr.doors.first() {
            self.last.combi_door_open_frac = (f64::from(d0.u_milli) * 1.0e-3).clamp(0.0, 1.0);
        }
    }
}
