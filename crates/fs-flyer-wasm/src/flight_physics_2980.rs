//! Remaining Wright Flyer flight-physics effects composed into [`crate::system::FlyerFlightSystem`]
//! from existing FrankenSim owner crates (Bead `frankensim-rc-1109-root-3gc12.29.80`):
//!
//! 1. **Wing-tip, canard, and propeller sand strikes + Impact Report**:
//!    - Exact body-frame contact geometry derived from `OpenLoopDesign` + `FlyerDynamicCard`
//!      (wing droop, canard span/height, counter-rotating propeller hubs) matching
//!      `apps/wright-flyer/src/flightView.ts::outlineOf`.
//!    - Physical contact forces & yaw/roll sand-catch impulses run inside
//!      [`crate::system::FlyerRailSkidContactComponent`] using the same variational
//!      unilateral secant + non-adhesive damping + isotropic Coulomb sand law (exact
//!      First-Law energy closure).
//!    - Phase-resolved swept blade capsule & swept feature localization delegates directly
//!      to [`fs_airscrew::swept_events`] (`build_blade_proxy`, `swept_prop_step`,
//!      `swept_feature_event`).
//! 2. **Engine torque curve + failure state + prelaunch rail equilibration**:
//!    - Speed-dependent 1903 Wright 4-cylinder torque curve + realistic chain efficiency
//!      and bearing viscous drag built atop [`fs_airscrew::drive::ShaftDrive`], with
//!      optional mid-flight partial-power or cutout failure (`EngineFailureMode`).
//!    - Mode-complete prelaunch equilibration check delegating to
//!      [`fs_flyer::equilibrate::equilibrate`] + [`fs_flyer::equilibrate::admit_for_branch`],
//!      paired with hold-back rail settling on [`crate::system::FlyerFlightSystem`].
//! 3. **Joint added mass ([`FluidAddedMassComponent`]) & Unsteady wake memory ([`UnsteadyWakeLagComponent`])**:
//!    - [`FluidAddedMassComponent`] implements [`fs_ports::Component`] + [`fs_ports::PortTangent`]
//!      with exact kinetic energy `0.5 * nu^T M_rr nu`, exact midpoint discrete-gradient
//!      forces/torques, and workless Euler–Poincaré bias from
//!      [`fs_mbd::added_mass::assemble_analytic_strip`].
//!    - [`UnsteadyWakeLagComponent`] implements [`fs_ports::Component`] using a shared-basis
//!      rational-Krylov [`fs_wing::romsched::ScheduledRom`] (`fs_wing::rom` +
//!      `fs_wing::romreduce` + `fs_wing::romsched`) over ground height `h/b`, applying the
//!      pure unsteady Wagner–Jones circulation lag decrement (`Delta_y = y_unsteady - y_qs`,
//!      vanishing identically in steady flight) with closed energy accounting.
//!
//! Every effect is opt-in via [`FlyerPhysicsOptions`]; leaving all disabled executes zero
//! extra code paths and reproduces the baseline flight bit-for-bit.

use fs_airscrew::drive::ShaftDrive;
use fs_airscrew::swept_events::{
    BladeCollisionProxyV1, SweptOutcome, SweptPropMotion, TerminalEvent, build_blade_proxy,
    swept_feature_event, swept_prop_step,
};
use fs_atmo::ou::{OuMode, STATIONARY_ANCHOR_TICK};
use fs_exec::Cx;
use fs_flyer::aircraft::OpenLoopDesign;
use fs_flyer::equilibrate::{
    EquilibrationSpec, PrelaunchBranch, Tick0State, admit_for_branch, equilibrate,
};
use fs_mbd::{UnitQuaternion, Vec3};
use fs_mbd::added_mass::{AeroGeneralizedLoads, Strip, assemble_analytic_strip, solve_joint};
use fs_mbd::prelaunch::TerrainGrid;
use fs_mbd::rigid_spine::RigidBody as SpineRigidBody;
use fs_ports::PortKind;
use fs_ports::component::{Class, Component, PortRole, PortSpec, PortTangent, Proposal, Receipt};
use fs_wing::control_linkage::CANARD_MECH_V1;
use fs_wing::images::CertifiedGround;
use fs_wing::prescribedwake::WakeOperatingPoint;
use fs_wing::rom::{A1Layout, assemble_a1_lti, wright_a1_layout_v1};
use fs_wing::romreduce::{ReducedLti, project, reduce_shared};
use fs_wing::romsched::{SchedulePoint, ScheduledRom};

use crate::system::{
    Dual, FlyerDynamicCard, FlyerSystemError, check_step_and_inputs, d3_add, d3_cross,
    d3_scale_f, dq_right_exp, dq_rotate_body_to_world, dq_rotate_world_to_body, from_vec3, nz, sid,
    to_vec3, v3_add, v3_cross, v3_dot, v3_norm, v3_scale, v3_sub,
};

/// Terrain grid half-extent [m] for flat Kitty Hawk sand plane `z_ned = 0`.
const SAND_TILE_HALF_M: f64 = 1_000.0;

/// Blade-proxy geometry uncertainty [m] (Wright propeller CAD/station digitization band).
pub const BLADE_PROXY_UNCERTAINTY_M: f64 = 0.002;

/// Realistic 1903 Wright chain-drive mechanical efficiency (23:8 bicycle roller chains).
pub const WRIGHT_CHAIN_EFFICIENCY: f64 = 0.95;

/// Realistic 1903 twin-propeller shaft + chain viscous drag [N*m*s/rad].
pub const WRIGHT_CHAIN_VISCOUS_DRAG_NMS: f64 = 0.08;

/// Opt-in flight physics extensions added for Bead `frankensim-rc-1109-root-3gc12.29.80`.
/// Default (`FlyerPhysicsOptions::default()`) disables every extension and reproduces the
/// baseline flight bit-for-bit.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FlyerPhysicsOptions {
    /// Physical wing-tip & canard sand contact impulses + phase-resolved `fs-airscrew`
    /// swept propeller blade/hub strike localization + [`AirframeImpactReport`].
    pub airframe_strikes: bool,
    /// Optional realistic IC engine torque curve, chain/bearing losses, and failure state.
    pub engine_curve: Option<EngineCurveSpec>,
    /// Settle the aircraft on the launch rail under a hold-back wire before release at `t = 0`.
    pub prelaunch_settle: bool,
    /// Compose [`FluidAddedMassComponent`] (`fs-mbd::added_mass` AnalyticStrip 6-DOF fluid inertia).
    pub added_mass: bool,
    /// Compose [`UnsteadyWakeLagComponent`] (`fs-wing::romsched` Wagner–Jones wake memory).
    pub unsteady_wake: bool,
}

// ============================================================================
// Item 1: Wing-tip, canard, and propeller sand strikes + Impact Report
// ============================================================================

/// Which non-skid structural or propulsion feature contacted Kitty Hawk sand first.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum StrikePart {
    /// No non-skid part has contacted the sand.
    #[default]
    None = 0,
    /// Left lower wingtip caught the sand.
    LeftWingTip = 1,
    /// Right lower wingtip caught the sand.
    RightWingTip = 2,
    /// Left lower canard corner caught the sand.
    LeftCanard = 3,
    /// Right lower canard corner caught the sand.
    RightCanard = 4,
    /// Left counter-rotating propeller blade struck the sand.
    LeftPropellerBlade = 5,
    /// Right counter-rotating propeller blade struck the sand.
    RightPropellerBlade = 6,
    /// Left propeller hub/drivetrain struck the sand.
    LeftPropellerHub = 7,
    /// Right propeller hub/drivetrain struck the sand.
    RightPropellerHub = 8,
}

impl StrikePart {
    /// Human-readable part label for crash / impact reporting.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::LeftWingTip => "left wingtip",
            Self::RightWingTip => "right wingtip",
            Self::LeftCanard => "left canard",
            Self::RightCanard => "right canard",
            Self::LeftPropellerBlade => "left propeller blade",
            Self::RightPropellerBlade => "right propeller blade",
            Self::LeftPropellerHub => "left propeller hub",
            Self::RightPropellerHub => "right propeller hub",
        }
    }
}

/// Physical airframe strike contact point in FRD body coordinates relative to CG.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AirframeStrikePoint {
    pub(crate) part: StrikePart,
    pub(crate) body_offset_m: [f64; 3],
    pub(crate) is_wingtip: bool,
}

/// Six physical non-skid contact points (left/right lower wingtip leading & trailing edges,
/// plus left/right lower canard leading corners) derived directly from `design` + `card`.
#[must_use]
pub(crate) fn airframe_strike_points(
    design: &OpenLoopDesign,
    card: &FlyerDynamicCard,
) -> [AirframeStrikePoint; 6] {
    let half_span = 0.5 * design.wing_span_m;
    let tip_z = card.wing_droop_m - design.cg_m[2];
    let wing_le_x = -design.cg_m[0];
    let wing_te_x = -design.wing_chord_m - design.cg_m[0];
    let canard_half = 0.5 * design.canard_span_m;
    let canard_x = design.canard_x_le_m - design.cg_m[0];
    // Lower canard plane z (largest +z_down of the two biplane surfaces).
    let canard_low_z = design.canard_z_m[0].max(design.canard_z_m[1]) - design.cg_m[2];
    [
        AirframeStrikePoint {
            part: StrikePart::LeftWingTip,
            body_offset_m: [wing_le_x, -half_span, tip_z],
            is_wingtip: true,
        },
        AirframeStrikePoint {
            part: StrikePart::LeftWingTip,
            body_offset_m: [wing_te_x, -half_span, tip_z],
            is_wingtip: true,
        },
        AirframeStrikePoint {
            part: StrikePart::RightWingTip,
            body_offset_m: [wing_le_x, half_span, tip_z],
            is_wingtip: true,
        },
        AirframeStrikePoint {
            part: StrikePart::RightWingTip,
            body_offset_m: [wing_te_x, half_span, tip_z],
            is_wingtip: true,
        },
        AirframeStrikePoint {
            part: StrikePart::LeftCanard,
            body_offset_m: [canard_x, -canard_half, canard_low_z],
            is_wingtip: false,
        },
        AirframeStrikePoint {
            part: StrikePart::RightCanard,
            body_offset_m: [canard_x, canard_half, canard_low_z],
            is_wingtip: false,
        },
    ]
}

/// Structured physical impact report emitted by [`crate::system::FlyerFlightSystem`]
/// combining coupled sand-contact impulses and phase-resolved `fs-airscrew::swept_events`.
#[derive(Clone, Debug, PartialEq)]
pub struct AirframeImpactReport {
    /// True once any wingtip, canard, propeller blade, or hub has struck the sand.
    pub any_strike: bool,
    /// First non-skid feature that struck the sand.
    pub first_part: StrikePart,
    /// Localized simulation time of the first strike [s] (`None` if clear).
    pub first_strike_time_s: Option<f64>,
    /// True if either lower wingtip struck the sand.
    pub wingtip_struck: bool,
    /// True if either lower canard corner struck the sand.
    pub canard_struck: bool,
    /// True if a phase-resolved propeller blade capsule struck the sand.
    pub propeller_blade_struck: bool,
    /// True if a propeller hub/drivetrain proxy struck the sand.
    pub propeller_hub_struck: bool,
    /// Terminal damage-model-unavailable event emitted on propeller blade or hub strike.
    pub blade_strike_terminal: Option<TerminalEvent>,
    /// Minimum conservative propeller disk-envelope clearance observed over the flight [m].
    pub min_prop_disk_clearance_m: f64,
    /// Number of steps where the propeller disk envelope came inside `DISK_WARN_CLEARANCE_M`.
    pub disk_warning_steps: u32,
    /// Peak normal force exerted by the sand on a wingtip [N].
    pub peak_wingtip_normal_n: f64,
    /// Peak tangential drag/friction force exerted by the sand on a wingtip [N].
    pub peak_wingtip_friction_n: f64,
    /// Peak normal force exerted by the sand on the canard [N].
    pub peak_canard_normal_n: f64,
    /// Peak tangential friction force exerted by the sand on the canard [N].
    pub peak_canard_friction_n: f64,
    /// Peak yawing moment generated by asymmetric airframe sand contact [N*m].
    pub peak_strike_yaw_moment_nm: f64,
    /// Content-addressed artifact ID of the certified `BladeCollisionProxyV1`.
    pub blade_proxy_artifact_id: String,
    /// Number of capsules per blade certified on the blade proxy.
    pub blade_proxy_capsules: usize,
}

impl AirframeImpactReport {
    /// Plain-English summary of what struck and the measured contact loads.
    #[must_use]
    pub fn summary_sentence(&self) -> String {
        if !self.any_strike {
            if self.min_prop_disk_clearance_m.is_finite() {
                return format!(
                    "No airframe or propeller sand strike (min propeller disk clearance {:.2} m).",
                    self.min_prop_disk_clearance_m
                );
            }
            return "No airframe or propeller sand strike.".into();
        }
        let t_str = self
            .first_strike_time_s
            .map_or_else(|| "?".into(), |t| format!("{t:.2} s"));
        let mut parts = Vec::new();
        if self.wingtip_struck {
            parts.push(format!(
                "wingtip peak normal {:.0} N / sand drag {:.0} N (yaw moment {:.0} N*m)",
                self.peak_wingtip_normal_n,
                self.peak_wingtip_friction_n,
                self.peak_strike_yaw_moment_nm
            ));
        }
        if self.canard_struck {
            parts.push(format!(
                "canard peak normal {:.0} N / sand drag {:.0} N",
                self.peak_canard_normal_n, self.peak_canard_friction_n
            ));
        }
        if self.propeller_blade_struck || self.propeller_hub_struck {
            parts.push("propeller struck sand (damage model unavailable)".into());
        }
        format!(
            "First strike: {} at {t_str} ({}).",
            self.first_part.label(),
            parts.join("; ")
        )
    }
}

/// Runtime state for phase-resolved swept propeller & airframe strike tracking.
#[derive(Clone, Debug)]
pub(crate) struct AirframeStrikeRuntime {
    rotor: fs_airscrew::Rotor,
    blade_proxy: BladeCollisionProxyV1,
    disk_arms_m: [[f64; 3]; 2],
    strike_points: [AirframeStrikePoint; 6],
    terrain: TerrainGrid,
    prev_pos_world_m: [f64; 3],
    prev_orient: UnitQuaternion,
    prev_theta_prop_rad: f64,
    report: AirframeImpactReport,
}

impl AirframeStrikeRuntime {
    pub(crate) fn new(
        design: &OpenLoopDesign,
        card: &FlyerDynamicCard,
        init_pos_world_m: [f64; 3],
        init_orient: UnitQuaternion,
    ) -> Result<Self, FlyerSystemError> {
        let blade_proxy = build_blade_proxy(&design.rotor, BLADE_PROXY_UNCERTAINTY_M)
            .map_err(|r| FlyerSystemError::InvalidCard(format!("{}: {}", r.code, r.message)))?;
        let terrain = TerrainGrid::new(
            2.0 * SAND_TILE_HALF_M,
            vec![vec![0.0, 0.0], vec![0.0, 0.0]],
        )
        .map_err(|r| FlyerSystemError::InvalidCard(format!("{}: {}", r.code, r.message)))?;
        let disk_arms_m = [
            v3_sub(design.disks[0].center_m, design.cg_m),
            v3_sub(design.disks[1].center_m, design.cg_m),
        ];
        let strike_points = airframe_strike_points(design, card);
        let report = AirframeImpactReport {
            any_strike: false,
            first_part: StrikePart::None,
            first_strike_time_s: None,
            wingtip_struck: false,
            canard_struck: false,
            propeller_blade_struck: false,
            propeller_hub_struck: false,
            blade_strike_terminal: None,
            min_prop_disk_clearance_m: f64::INFINITY,
            disk_warning_steps: 0,
            peak_wingtip_normal_n: 0.0,
            peak_wingtip_friction_n: 0.0,
            peak_canard_normal_n: 0.0,
            peak_canard_friction_n: 0.0,
            peak_strike_yaw_moment_nm: 0.0,
            blade_proxy_artifact_id: blade_proxy.artifact_id.clone(),
            blade_proxy_capsules: blade_proxy.capsules.len(),
        };
        Ok(Self {
            rotor: design.rotor.clone(),
            blade_proxy,
            disk_arms_m,
            strike_points,
            terrain,
            prev_pos_world_m: init_pos_world_m,
            prev_orient: init_orient,
            prev_theta_prop_rad: 0.0,
            report,
        })
    }

    #[must_use]
    pub(crate) fn report(&self) -> &AirframeImpactReport {
        &self.report
    }

    /// Update swept propeller blade/hub & airframe segment strike localization across one
    /// accepted simulation step `[t0_s, t0_s + dt_s]`, merging peak coupled sand forces.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn observe_accepted_step(
        &mut self,
        t0_s: f64,
        dt_s: f64,
        pos1_world_m: [f64; 3],
        orient1: UnitQuaternion,
        theta1_prop_rad: f64,
        omega_prop_rad_s: f64,
        wingtip_normal_n: f64,
        wingtip_friction_n: f64,
        canard_normal_n: f64,
        canard_friction_n: f64,
        strike_yaw_moment_nm: f64,
    ) {
        self.report.peak_wingtip_normal_n = self.report.peak_wingtip_normal_n.max(wingtip_normal_n);
        self.report.peak_wingtip_friction_n = self
            .report
            .peak_wingtip_friction_n
            .max(wingtip_friction_n);
        self.report.peak_canard_normal_n = self.report.peak_canard_normal_n.max(canard_normal_n);
        self.report.peak_canard_friction_n =
            self.report.peak_canard_friction_n.max(canard_friction_n);
        self.report.peak_strike_yaw_moment_nm = self
            .report
            .peak_strike_yaw_moment_nm
            .max(strike_yaw_moment_nm.abs());

        if dt_s > 0.0 && dt_s.is_finite() {
            let mut record = |part: StrikePart, t_abs: f64| {
                self.report.any_strike = true;
                match part {
                    StrikePart::LeftWingTip | StrikePart::RightWingTip => {
                        self.report.wingtip_struck = true;
                    }
                    StrikePart::LeftCanard | StrikePart::RightCanard => {
                        self.report.canard_struck = true;
                    }
                    StrikePart::LeftPropellerBlade | StrikePart::RightPropellerBlade => {
                        self.report.propeller_blade_struck = true;
                        self.report.blade_strike_terminal =
                            Some(TerminalEvent::DamageModelUnavailable);
                    }
                    StrikePart::LeftPropellerHub | StrikePart::RightPropellerHub => {
                        self.report.propeller_hub_struck = true;
                        self.report.blade_strike_terminal =
                            Some(TerminalEvent::DamageModelUnavailable);
                    }
                    StrikePart::None => {}
                }
                if self
                    .report
                    .first_strike_time_s
                    .is_none_or(|prev| t_abs < prev)
                {
                    self.report.first_strike_time_s = Some(t_abs);
                    self.report.first_part = part;
                }
            };

            let to_terrain = |p_ned: [f64; 3]| -> [f64; 3] {
                [
                    (p_ned[0] + SAND_TILE_HALF_M).clamp(0.0, 2.0 * SAND_TILE_HALF_M),
                    (p_ned[1] + SAND_TILE_HALF_M).clamp(0.0, 2.0 * SAND_TILE_HALF_M),
                    -p_ned[2],
                ]
            };
            let pt_world = |pos: [f64; 3], q: UnitQuaternion, r_b: [f64; 3]| -> [f64; 3] {
                v3_add(pos, from_vec3(q.rotate_body_to_world(to_vec3(r_b))))
            };

            // 1. Swept wingtip segments (LE -> TE) and canard corner segments via `swept_feature_event`.
            let left_tip0 = (
                to_terrain(pt_world(
                    self.prev_pos_world_m,
                    self.prev_orient,
                    self.strike_points[0].body_offset_m,
                )),
                to_terrain(pt_world(
                    self.prev_pos_world_m,
                    self.prev_orient,
                    self.strike_points[1].body_offset_m,
                )),
            );
            let left_tip1 = (
                to_terrain(pt_world(
                    pos1_world_m,
                    orient1,
                    self.strike_points[0].body_offset_m,
                )),
                to_terrain(pt_world(
                    pos1_world_m,
                    orient1,
                    self.strike_points[1].body_offset_m,
                )),
            );
            if let Ok(Some(t_loc)) =
                swept_feature_event(left_tip0, left_tip1, 0.0, dt_s, &self.terrain)
            {
                record(StrikePart::LeftWingTip, t0_s + t_loc);
            }

            let right_tip0 = (
                to_terrain(pt_world(
                    self.prev_pos_world_m,
                    self.prev_orient,
                    self.strike_points[2].body_offset_m,
                )),
                to_terrain(pt_world(
                    self.prev_pos_world_m,
                    self.prev_orient,
                    self.strike_points[3].body_offset_m,
                )),
            );
            let right_tip1 = (
                to_terrain(pt_world(
                    pos1_world_m,
                    orient1,
                    self.strike_points[2].body_offset_m,
                )),
                to_terrain(pt_world(
                    pos1_world_m,
                    orient1,
                    self.strike_points[3].body_offset_m,
                )),
            );
            if let Ok(Some(t_loc)) =
                swept_feature_event(right_tip0, right_tip1, 0.0, dt_s, &self.terrain)
            {
                record(StrikePart::RightWingTip, t0_s + t_loc);
            }

            for (idx, part) in [(4, StrikePart::LeftCanard), (5, StrikePart::RightCanard)] {
                let c0 = to_terrain(pt_world(
                    self.prev_pos_world_m,
                    self.prev_orient,
                    self.strike_points[idx].body_offset_m,
                ));
                let c1 = to_terrain(pt_world(
                    pos1_world_m,
                    orient1,
                    self.strike_points[idx].body_offset_m,
                ));
                if let Ok(Some(t_loc)) =
                    swept_feature_event((c0, c0), (c1, c1), 0.0, dt_s, &self.terrain)
                {
                    record(part, t0_s + t_loc);
                }
            }

            // 2. Phase-resolved swept blade/hub localization for both counter-rotating propellers.
            let roll0 = roll_angle_of(self.prev_orient);
            for (disk_idx, sign, blade_part, hub_part) in [
                (
                    0,
                    1.0_f64,
                    StrikePart::LeftPropellerBlade,
                    StrikePart::LeftPropellerHub,
                ),
                (
                    1,
                    -1.0_f64,
                    StrikePart::RightPropellerBlade,
                    StrikePart::RightPropellerHub,
                ),
            ] {
                let hub0 = to_terrain(pt_world(
                    self.prev_pos_world_m,
                    self.prev_orient,
                    self.disk_arms_m[disk_idx],
                ));
                let hub1 = to_terrain(pt_world(pos1_world_m, orient1, self.disk_arms_m[disk_idx]));
                let min_hub_clear = hub0[2].min(hub1[2]) - self.rotor.radius_m;
                self.report.min_prop_disk_clearance_m =
                    self.report.min_prop_disk_clearance_m.min(min_hub_clear);
                // Fast bounding-sphere skip when the entire rotor disk sits > 0.25 m above sand,
                // preserving exact equivalence while staying sub-millisecond in normal flight.
                if min_hub_clear <= 0.25 {
                    let motion = SweptPropMotion {
                        hub0_m: hub0,
                        hub1_m: hub1,
                        theta0_rad: sign * self.prev_theta_prop_rad + roll0,
                        omega_rad_s: sign * omega_prop_rad_s,
                        dt_s,
                    };
                    if let Ok(rep) =
                        swept_prop_step(&self.rotor, &self.blade_proxy, &motion, &self.terrain)
                    {
                        if let Some(warn) = rep.disk_warning {
                            self.report.min_prop_disk_clearance_m = self
                                .report
                                .min_prop_disk_clearance_m
                                .min(warn.min_clearance_m);
                            self.report.disk_warning_steps += 1;
                        }
                        match rep.outcome {
                            SweptOutcome::Clear => {}
                            SweptOutcome::BladeStrike { t_event_s, .. } => {
                                record(blade_part, t0_s + t_event_s);
                            }
                            SweptOutcome::HubStrike { t_event_s } => {
                                record(hub_part, t0_s + t_event_s);
                            }
                        }
                    }
                }
            }
        }

        self.prev_pos_world_m = pos1_world_m;
        self.prev_orient = orient1;
        self.prev_theta_prop_rad = theta1_prop_rad;
    }
}

fn roll_angle_of(q: UnitQuaternion) -> f64 {
    let [w, x, y, z] = q.components();
    let sinr_cosp = 2.0 * (w * x + y * z);
    let cosr_cosp = 1.0 - 2.0 * (x * x + y * y);
    sinr_cosp.atan2(cosr_cosp)
}

// ============================================================================
// Item 2: Engine torque curve, chain losses, failure state & prelaunch settle
// ============================================================================

/// Optional in-flight engine failure / power-loss event.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum EngineFailureMode {
    /// Normal running engine following the throttle command.
    #[default]
    Nominal,
    /// Engine drops to `power_fraction` in `[0, 1]` for `t >= at_time_s` (e.g. fouled cylinder).
    PartialPower {
        /// Remaining fraction of engine combustion torque `[0, 1]`.
        power_fraction: f64,
        /// Simulation time when partial loss occurs [s].
        at_time_s: f64,
    },
    /// Complete engine cutout (`0` combustion torque, chain/bearing drag active) for `t >= at_time_s`.
    Cutout {
        /// Simulation time when the engine cuts out [s].
        at_time_s: f64,
    },
}

/// Realistic 1903 Wright 4-cylinder IC torque-speed curve + chain transmission losses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EngineCurveSpec {
    /// Chain drive efficiency in `(0, 1]` (default `0.95` for dual roller chains).
    pub transmission_efficiency: f64,
    /// Propeller shaft + chain viscous drag [N*m*s/rad] (default `0.08`).
    pub prop_viscous_drag_nms: f64,
    /// Apply realistic IC volumetric-efficiency torque roll-off away from rated RPM.
    pub ic_torque_rolloff: bool,
    /// Optional engine failure / cutout schedule.
    pub failure: EngineFailureMode,
}

impl EngineCurveSpec {
    /// Declared 1903 Wright 4-cylinder IC torque curve with 95% chain efficiency and
    /// `0.08 N*m*s/rad` bearing/chain viscous drag.
    #[must_use]
    pub const fn wright_1903_realistic() -> Self {
        Self {
            transmission_efficiency: WRIGHT_CHAIN_EFFICIENCY,
            prop_viscous_drag_nms: WRIGHT_CHAIN_VISCOUS_DRAG_NMS,
            ic_torque_rolloff: true,
            failure: EngineFailureMode::Nominal,
        }
    }

    /// Build the underlying [`fs_airscrew::drive::ShaftDrive`] matching the rated power and
    /// 23:8 chain ratio of `base_drive`.
    ///
    /// # Errors
    /// Returns [`FlyerSystemError::InvalidCard`] on out-of-range parameters.
    pub fn build_shaft_drive(&self, base_drive: &ShaftDrive) -> Result<ShaftDrive, FlyerSystemError> {
        let eta = self.transmission_efficiency;
        let drag = self.prop_viscous_drag_nms;
        if !(eta.is_finite() && eta > 0.0 && eta <= 1.0 && drag.is_finite() && drag >= 0.0) {
            return Err(FlyerSystemError::InvalidCard(format!(
                "invalid engine curve efficiency={eta} drag={drag}"
            )));
        }
        match self.failure {
            EngineFailureMode::Nominal => {}
            EngineFailureMode::PartialPower {
                power_fraction,
                at_time_s,
            } => {
                if !(power_fraction.is_finite()
                    && (0.0..=1.0).contains(&power_fraction)
                    && at_time_s.is_finite()
                    && at_time_s >= 0.0)
                {
                    return Err(FlyerSystemError::InvalidCard(
                        "invalid PartialPower failure spec".into(),
                    ));
                }
            }
            EngineFailureMode::Cutout { at_time_s } => {
                if !(at_time_s.is_finite() && at_time_s >= 0.0) {
                    return Err(FlyerSystemError::InvalidCard(
                        "invalid Cutout failure time".into(),
                    ));
                }
            }
        }
        let ratio = 23.0 / 8.0;
        let rated_engine_omega = base_drive.rated_prop_speed_rad_s() * ratio;
        ShaftDrive::new(base_drive.rated_power_w(), rated_engine_omega, ratio, eta, drag)
            .map_err(|r| FlyerSystemError::InvalidCard(format!("{}: {}", r.code, r.message)))
    }

    /// Evaluate net propeller shaft torque [N*m] (signed: negative brakes the shaft when
    /// cut out or windmilling through bearing drag) at `(omega_prop_rad_s, throttle, time_s)`.
    #[must_use]
    pub fn prop_torque_nm(
        &self,
        drive: &ShaftDrive,
        engine_share: f64,
        omega_prop_rad_s: f64,
        throttle: f64,
        time_s: f64,
    ) -> f64 {
        let fail_scale = match self.failure {
            EngineFailureMode::Nominal => 1.0,
            EngineFailureMode::PartialPower {
                power_fraction,
                at_time_s,
            } => {
                if time_s >= at_time_s {
                    power_fraction
                } else {
                    1.0
                }
            }
            EngineFailureMode::Cutout { at_time_s } => {
                if time_s >= at_time_s {
                    0.0
                } else {
                    1.0
                }
            }
        };
        let th = (throttle.clamp(0.0, 1.0) * fail_scale).clamp(0.0, 1.0);
        let om = omega_prop_rad_s.max(0.0);
        // Smooth naturally-aspirated 4-cylinder IC volumetric torque envelope normalized to
        // 1.0 at rated speed (omega_ratio = 1.0), peaking modestly (+4%) at 0.78*rated and
        // rolling off smoothly at low cranking speeds (< 0.4*rated) and high overspeed.
        let ic_factor = if self.ic_torque_rolloff && th > 0.0 {
            let r = (om / drive.rated_prop_speed_rad_s()).clamp(0.0, 2.0);
            let peak_r = 0.78;
            let raw = (1.04 - 0.82 * (r - peak_r) * (r - peak_r)).clamp(0.35, 1.04);
            let at_rated = 1.04 - 0.82 * (1.0 - peak_r) * (1.0 - peak_r);
            (raw / at_rated).clamp(0.35, 1.08)
        } else {
            1.0
        };
        let eval_omega = if th > 0.0 { om.max(1.0) } else { om };
        match drive.evaluate(eval_omega, th) {
            Ok(pt) => {
                let bearing = self.prop_viscous_drag_nms * om;
                let source_net = (pt.prop_torque_nm + bearing) * engine_share * ic_factor;
                source_net - bearing
            }
            Err(_) => -self.prop_viscous_drag_nms * om,
        }
    }
}

/// Run [`fs_flyer::equilibrate::equilibrate`] and [`fs_flyer::equilibrate::admit_for_branch`]
/// directly against `design` and `card` for the canonical Kitty Hawk rail or free-air branch.
///
/// # Errors
/// Propagates `fs-flyer::equilibrate` refusals.
pub fn run_library_prelaunch_equilibration(
    design: &OpenLoopDesign,
    card: &FlyerDynamicCard,
    branch: PrelaunchBranch,
    seed: u64,
) -> Result<Tick0State, FlyerSystemError> {
    let map_ou = |e: fs_atmo::Refusal| {
        FlyerSystemError::InvalidCard(format!("{}: {}", e.code, e.message))
    };
    let spec = EquilibrationSpec {
        branch,
        seed,
        ou_modes: vec![
            OuMode::from_correlation_time(1.0, 2.5).map_err(map_ou)?,
            OuMode::from_correlation_time(0.5, 2.0).map_err(map_ou)?,
            OuMode::from_correlation_time(0.2, 1.0).map_err(map_ou)?,
        ],
        anchor_tick: STATIONARY_ANCHOR_TICK,
        preroll_ticks: 960,
        rho_kg_m3: card.rho_kg_m3,
        trim_start: [
            card.level_speed_mps.max(10.0),
            0.08,
            card.initial_canard_rad,
            card.initial_omega_prop_rad_s.max(25.0),
        ],
    };
    let state = equilibrate(design, &CANARD_MECH_V1, &spec)
        .map_err(|r| FlyerSystemError::AeroRefusal(format!("{}: {}", r.code, r.message)))?;
    admit_for_branch(&state, branch)
        .map_err(|r| FlyerSystemError::AeroRefusal(format!("{}: {}", r.code, r.message)))?;
    Ok(state)
}

// ============================================================================
// Item 3a: FluidAddedMassComponent (`fs-mbd::added_mass` AnalyticStrip 6-DOF)
// ============================================================================

/// Build the flat-plate [`fs_mbd::added_mass::Strip`] set representing the Wright Flyer's
/// biplane main wings, biplane canard, and twin vertical rudders in FRD body coordinates
/// relative to CG.
#[must_use]
pub fn build_flyer_added_mass_strips(
    design: &OpenLoopDesign,
    card: &FlyerDynamicCard,
) -> Vec<Strip> {
    let mut strips = Vec::with_capacity(6);
    let wing_x = -0.5 * design.wing_chord_m - design.cg_m[0];
    let wing_lower_z = 0.5 * card.wing_droop_m - design.cg_m[2];
    let wing_upper_z = wing_lower_z - design.wing_gap_m;
    // Main biplane wings (normal = [0, 0, -1], span axis = [0, 1, 0]).
    strips.push(Strip {
        name: "wing-lower",
        chord_m: design.wing_chord_m,
        span_m: design.wing_span_m,
        position_m: [wing_x, 0.0, wing_lower_z],
        normal: [0.0, 0.0, -1.0],
        span_axis: [0.0, 1.0, 0.0],
        control_coord: None,
        control_gain: 0.0,
        control_angular_gain: [0.0; 3],
    });
    strips.push(Strip {
        name: "wing-upper",
        chord_m: design.wing_chord_m,
        span_m: design.wing_span_m,
        position_m: [wing_x, 0.0, wing_upper_z],
        normal: [0.0, 0.0, -1.0],
        span_axis: [0.0, 1.0, 0.0],
        control_coord: None,
        control_gain: 0.0,
        control_angular_gain: [0.0; 3],
    });
    // Biplane canard planes.
    let canard_x = design.canard_x_le_m - 0.5 * design.canard_chord_m - design.cg_m[0];
    strips.push(Strip {
        name: "canard-lower",
        chord_m: design.canard_chord_m,
        span_m: design.canard_span_m,
        position_m: [canard_x, 0.0, design.canard_z_m[0] - design.cg_m[2]],
        normal: [0.0, 0.0, -1.0],
        span_axis: [0.0, 1.0, 0.0],
        control_coord: None,
        control_gain: 0.0,
        control_angular_gain: [0.0; 3],
    });
    strips.push(Strip {
        name: "canard-upper",
        chord_m: design.canard_chord_m,
        span_m: design.canard_span_m,
        position_m: [canard_x, 0.0, design.canard_z_m[1] - design.cg_m[2]],
        normal: [0.0, 0.0, -1.0],
        span_axis: [0.0, 1.0, 0.0],
        control_coord: None,
        control_gain: 0.0,
        control_angular_gain: [0.0; 3],
    });
    // Twin vertical rudders (normal = [0, 1, 0], span axis = [0, 0, 1]).
    let rudder_height = (0.5 * card.rudder_area_m2 / card.rudder_chord_m.max(0.05)).max(0.1);
    let rudder_x = card.rudder_arm_m - design.cg_m[0];
    let rudder_z = card.rudder_z_center_m - design.cg_m[2];
    strips.push(Strip {
        name: "rudder-left",
        chord_m: card.rudder_chord_m,
        span_m: rudder_height,
        position_m: [rudder_x, -card.rudder_half_spacing_m, rudder_z],
        normal: [0.0, 1.0, 0.0],
        span_axis: [0.0, 0.0, 1.0],
        control_coord: None,
        control_gain: 0.0,
        control_angular_gain: [0.0; 3],
    });
    strips.push(Strip {
        name: "rudder-right",
        chord_m: card.rudder_chord_m,
        span_m: rudder_height,
        position_m: [rudder_x, card.rudder_half_spacing_m, rudder_z],
        normal: [0.0, 1.0, 0.0],
        span_axis: [0.0, 0.0, 1.0],
        control_coord: None,
        control_gain: 0.0,
        control_angular_gain: [0.0; 3],
    });
    strips
}

/// State owned by [`FluidAddedMassComponent`]: body orientation + 6-DOF body velocity
/// `nu_body = [vx, vy, vz, p, q, r]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FluidAddedMassState {
    /// Shadow body->world orientation matching `RigidBody`.
    pub orientation: UnitQuaternion,
    /// Fluid-entrained body-frame generalized velocity `[v_body; omega_body]`.
    pub nu_body: [f64; 6],
}

/// First-class port-Hamiltonian [`fs_ports::Component`] wrapping
/// [`fs_mbd::added_mass::assemble_analytic_strip`].
///
/// Stored kinetic energy is `0.5 * nu^T M_rr nu`; discrete midpoint forces + workless
/// Euler–Poincaré bias conserve energy identically (`dissipated_j = 0`, First-Law residual
/// at machine epsilon).
#[derive(Clone, Debug)]
pub struct FluidAddedMassComponent {
    rho_kg_m3: f64,
    strips: Vec<Strip>,
    m_rr: [[f64; 6]; 6],
    ports: [PortSpec; 2],
}

impl FluidAddedMassComponent {
    /// Construct from `design`, `card`, and fluid density `rho_kg_m3`.
    ///
    /// # Errors
    /// Propagates [`fs_mbd::added_mass::assemble_analytic_strip`] refusals.
    pub fn from_design(
        design: &OpenLoopDesign,
        card: &FlyerDynamicCard,
        rho_kg_m3: f64,
    ) -> Result<Self, FlyerSystemError> {
        let strips = build_flyer_added_mass_strips(design, card);
        let assembled = assemble_analytic_strip(rho_kg_m3, &strips, 0, &[0.0; 6], &[])
            .map_err(|r| FlyerSystemError::InvalidCard(format!("{}: {}", r.code, r.message)))?;
        let ports = [
            PortSpec::power(
                sid("airframe_force"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                nz(3),
            )
            .expect("added_mass.airframe_force"),
            PortSpec::power(
                sid("airframe_torque"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::FlowIn,
                nz(3),
            )
            .expect("added_mass.airframe_torque"),
        ];
        Ok(Self {
            rho_kg_m3,
            strips,
            m_rr: assembled.m_added_rr,
            ports,
        })
    }

    /// Assembled 6x6 symmetric added-mass matrix `M_rr` in body FRD coordinates.
    #[must_use]
    pub const fn m_rr(&self) -> &[[f64; 6]; 6] {
        &self.m_rr
    }

    /// Verify this component's assembled `M_rr` and workless Euler–Poincaré bias directly
    /// against [`fs_mbd::added_mass::assemble_analytic_strip`] and [`fs_mbd::added_mass::solve_joint`].
    ///
    /// # Errors
    /// Propagates `fs_mbd::added_mass` refusals.
    pub fn check_library_solve_joint(
        &self,
        card: &FlyerDynamicCard,
        nu_body: [f64; 6],
        q_rigid_nonaccel: [f64; 6],
    ) -> Result<(AeroGeneralizedLoads, [f64; 6]), FlyerSystemError> {
        let mut loads = assemble_analytic_strip(self.rho_kg_m3, &self.strips, 0, &nu_body, &[])
            .map_err(|r| FlyerSystemError::AeroRefusal(format!("{}: {}", r.code, r.message)))?;
        loads.q_rigid_nonaccel = q_rigid_nonaccel;
        let body = SpineRigidBody::new(
            card.mass_kg,
            [card.ixx_kg_m2, card.iyy_kg_m2, card.izz_kg_m2],
        )
        .map_err(|r| FlyerSystemError::InvalidCard(format!("{}: {}", r.code, r.message)))?;
        let (acc, _ctrl) = solve_joint(&body, &[], &loads)
            .map_err(|r| FlyerSystemError::AeroRefusal(format!("{}: {}", r.code, r.message)))?;
        let mut acc6 = [0.0; 6];
        acc6.copy_from_slice(&acc[..6]);
        Ok((loads, acc6))
    }

    #[inline]
    fn kinetic_energy_j(&self, nu: [f64; 6]) -> f64 {
        let mut sum = 0.0;
        for i in 0..6 {
            let mut row = 0.0;
            for j in 0..6 {
                row += self.m_rr[i][j] * nu[j];
            }
            sum += nu[i] * row;
        }
        0.5 * sum
    }

    #[inline]
    fn mul_m_rr(&self, v: [f64; 6]) -> [f64; 6] {
        let mut out = [0.0; 6];
        for i in 0..6 {
            let mut s = 0.0;
            for j in 0..6 {
                s += self.m_rr[i][j] * v[j];
            }
            out[i] = s;
        }
        out
    }

    #[inline]
    fn mul_m_rr_dual(&self, v: [Dual; 6]) -> [Dual; 6] {
        let mut out = [Dual::c(0.0); 6];
        for i in 0..6 {
            let mut s = Dual::c(0.0);
            for j in 0..6 {
                s = s.add(v[j].scale(self.m_rr[i][j]));
            }
            out[i] = s;
        }
        out
    }
}

impl Component for FluidAddedMassComponent {
    type State = FluidAddedMassState;
    type Error = FlyerSystemError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, state: &Self::State) -> Result<f64, Self::Error> {
        Ok(self.kinetic_energy_j(state.nu_body))
    }

    fn propose(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        check_step_and_inputs(dt_s, inputs, cx)?;
        let v_mid_w = [-inputs[0], -inputs[1], -inputs[2]];
        let omega_mid_b = [-inputs[3], -inputs[4], -inputs[5]];

        let q0 = old.orientation;
        let q1 = q0
            .right_exp(to_vec3(v3_scale(omega_mid_b, dt_s)))
            .map_err(|e| FlyerSystemError::RigidBody(e.to_string()))?;

        let r_bar_mul = |u: [f64; 3]| -> [f64; 3] {
            let a = from_vec3(q0.rotate_body_to_world(to_vec3(u)));
            let b = from_vec3(q1.rotate_body_to_world(to_vec3(u)));
            v3_scale(v3_add(a, b), 0.5)
        };
        let r_bar_t_mul = |w: [f64; 3]| -> [f64; 3] {
            let a = from_vec3(q0.rotate_world_to_body(to_vec3(w)));
            let b = from_vec3(q1.rotate_world_to_body(to_vec3(w)));
            v3_scale(v3_add(a, b), 0.5)
        };

        let v_mid_b = r_bar_t_mul(v_mid_w);
        let nu_mid = [
            v_mid_b[0],
            v_mid_b[1],
            v_mid_b[2],
            omega_mid_b[0],
            omega_mid_b[1],
            omega_mid_b[2],
        ];
        let mut nu1 = [0.0; 6];
        let mut dnu_dt = [0.0; 6];
        let inv_dt = 1.0 / dt_s;
        for i in 0..6 {
            nu1[i] = 2.0 * nu_mid[i] - old.nu_body[i];
            dnu_dt[i] = (nu1[i] - old.nu_body[i]) * inv_dt;
        }
        let m_acc = self.mul_m_rr(dnu_dt);

        // Workless Euler–Poincaré gyroscopic bias on added momentum `p = M_rr * nu_mid`:
        // Identical formula to `fs_mbd::added_mass::assemble_analytic_strip`.
        let p_mid = self.mul_m_rr(nu_mid);
        let p_lin = [p_mid[0], p_mid[1], p_mid[2]];
        let p_ang = [p_mid[3], p_mid[4], p_mid[5]];
        let bias_lin = v3_scale(v3_cross(omega_mid_b, p_lin), -1.0);
        let bias_ang = v3_scale(
            v3_add(v3_cross(omega_mid_b, p_ang), v3_cross(v_mid_b, p_lin)),
            -1.0,
        );

        let f_body = [
            -m_acc[0] + bias_lin[0],
            -m_acc[1] + bias_lin[1],
            -m_acc[2] + bias_lin[2],
        ];
        let tau_body = [
            -m_acc[3] + bias_ang[0],
            -m_acc[4] + bias_ang[1],
            -m_acc[5] + bias_ang[2],
        ];
        let f_world = r_bar_mul(f_body);

        outputs[0..3].copy_from_slice(&f_world);
        outputs[3..6].copy_from_slice(&tau_body);

        *new = FluidAddedMassState {
            orientation: q1,
            nu_body: nu1,
        };

        let e0 = self.kinetic_energy_j(old.nu_body);
        let e1 = self.kinetic_energy_j(nu1);
        let scale_j = e0
            + e1
            + (v3_norm(f_world) * v3_norm(v_mid_w) + v3_norm(tau_body) * v3_norm(omega_mid_b))
                * dt_s
            + 1.0;

        Ok(Proposal::Step(Receipt {
            stored_change_j: e1 - e0,
            dissipated_j: 0.0,
            numerical_loss_j: 0.0,
            entropy_generated_j_per_k: 0.0,
            energy_tolerance_j: 256.0 * f64::EPSILON * scale_j,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

impl PortTangent for FluidAddedMassComponent {
    fn jvp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        d_inputs: &[f64],
        d_outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        check_step_and_inputs(dt_s, inputs, cx)?;
        let v_mid_w = [
            Dual::var(-inputs[0], -d_inputs[0]),
            Dual::var(-inputs[1], -d_inputs[1]),
            Dual::var(-inputs[2], -d_inputs[2]),
        ];
        let omega_mid_b = [
            Dual::var(-inputs[3], -d_inputs[3]),
            Dual::var(-inputs[4], -d_inputs[4]),
            Dual::var(-inputs[5], -d_inputs[5]),
        ];
        let q0 = old.orientation;
        let q0c = q0.components();
        let q0d = [
            Dual::c(q0c[0]),
            Dual::c(q0c[1]),
            Dual::c(q0c[2]),
            Dual::c(q0c[3]),
        ];
        let q1 = dq_right_exp(q0, d3_scale_f(omega_mid_b, dt_s));

        let r_bar_mul = |u: [Dual; 3]| -> [Dual; 3] {
            let a = dq_rotate_body_to_world(q0d, u);
            let b = dq_rotate_body_to_world(q1, u);
            d3_scale_f(d3_add(a, b), 0.5)
        };
        let r_bar_t_mul = |w: [Dual; 3]| -> [Dual; 3] {
            let a = dq_rotate_world_to_body(q0d, w);
            let b = dq_rotate_world_to_body(q1, w);
            d3_scale_f(d3_add(a, b), 0.5)
        };

        let v_mid_b = r_bar_t_mul(v_mid_w);
        let nu_mid = [
            v_mid_b[0],
            v_mid_b[1],
            v_mid_b[2],
            omega_mid_b[0],
            omega_mid_b[1],
            omega_mid_b[2],
        ];
        let two_over_dt = 2.0 / dt_s;
        let mut dnu_dt = [Dual::c(0.0); 6];
        for i in 0..6 {
            dnu_dt[i] = nu_mid[i].sub(Dual::c(old.nu_body[i])).scale(two_over_dt);
        }
        let m_acc = self.mul_m_rr_dual(dnu_dt);
        let p_mid = self.mul_m_rr_dual(nu_mid);
        let p_lin = [p_mid[0], p_mid[1], p_mid[2]];
        let p_ang = [p_mid[3], p_mid[4], p_mid[5]];
        let bias_lin = d3_scale_f(d3_cross(omega_mid_b, p_lin), -1.0);
        let bias_ang = d3_scale_f(
            d3_add(d3_cross(omega_mid_b, p_ang), d3_cross(v_mid_b, p_lin)),
            -1.0,
        );

        let f_body = [
            bias_lin[0].sub(m_acc[0]),
            bias_lin[1].sub(m_acc[1]),
            bias_lin[2].sub(m_acc[2]),
        ];
        let tau_body = [
            bias_ang[0].sub(m_acc[3]),
            bias_ang[1].sub(m_acc[4]),
            bias_ang[2].sub(m_acc[5]),
        ];
        let f_world = r_bar_mul(f_body);
        d_outputs[0] = f_world[0].d;
        d_outputs[1] = f_world[1].d;
        d_outputs[2] = f_world[2].d;
        d_outputs[3] = tau_body[0].d;
        d_outputs[4] = tau_body[1].d;
        d_outputs[5] = tau_body[2].d;
        Ok(())
    }

    fn vjp(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        bar_outputs: &[f64],
        bar_inputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<(), Self::Error> {
        check_step_and_inputs(dt_s, inputs, cx)?;
        if !bar_outputs.iter().all(|v| v.is_finite()) {
            return Err(FlyerSystemError::NonFiniteInput);
        }
        let mut unit = [0.0_f64; 6];
        let mut col = [0.0_f64; 6];
        for k in 0..6 {
            unit[k] = 1.0;
            self.jvp(old, dt_s, inputs, &unit, &mut col, cx)?;
            unit[k] = 0.0;
            let mut acc = 0.0_f64;
            for r in 0..6 {
                acc += bar_outputs[r] * col[r];
            }
            bar_inputs[k] = acc;
        }
        Ok(())
    }
}

// ============================================================================
// Item 3b: UnsteadyWakeLagComponent (`fs-wing::rom` + `romreduce` + `romsched`)
// ============================================================================

/// State owned by [`UnsteadyWakeLagComponent`].
#[derive(Clone, Debug, PartialEq)]
pub struct UnsteadyWakeLagState {
    /// Shadow CG world NED position [m] for ground height `h/b`.
    pub pos_world_m: [f64; 3],
    /// Shadow body->world orientation.
    pub orientation: UnitQuaternion,
    /// Shared-basis reduced wake lag coordinates `x_rom` (length `rom.order`).
    pub x_rom: Vec<f64>,
    /// True once initialized to the quasi-static equilibrium of the first step.
    pub initialized: bool,
    /// Diagnostic: last unsteady wing lift lag decrement [N].
    pub last_delta_wing_lift_n: f64,
    /// Diagnostic: last unsteady canard lift lag decrement [N].
    pub last_delta_canard_lift_n: f64,
}

/// First-class [`fs_ports::Component`] applying the pure Wagner–Jones unsteady wake
/// circulation lag decrement (`Delta_y = y_unsteady(x, u) - y_quasistatic(u)`) from a
/// shared-basis rational-Krylov [`ScheduledRom`] scheduled over ground height `h/b`.
///
/// In steady flight (`u = const`), `Delta_y == 0` identically; during pitch, canard, or
/// gust transients, the shed trailing wake delays the circulatory lift buildup without
/// double-counting the quasi-static VLM lift owned by `LiftingSurfaceComponent`.
#[derive(Clone, Debug)]
pub struct UnsteadyWakeLagComponent {
    rom: ScheduledRom,
    span_b_m: f64,
    v_ref_mps: f64,
    wing_arm_x_m: f64,
    canard_arm_x_m: f64,
    reduction_digest: String,
    ports: [PortSpec; 5],
}

impl UnsteadyWakeLagComponent {
    /// Assemble ground-height anchor FOMs via [`fs_wing::rom::assemble_a1_lti`], reduce
    /// onto one shared rational-Krylov basis via [`fs_wing::romreduce::reduce_shared`],
    /// and schedule across `h/b in [0.12, 5.0]` via [`fs_wing::romsched::ScheduledRom`].
    ///
    /// # Errors
    /// Propagates `fs-wing::rom` / `romreduce` / `romsched` refusals.
    pub fn from_design(
        design: &OpenLoopDesign,
        card: &FlyerDynamicCard,
        rho_kg_m3: f64,
    ) -> Result<Self, FlyerSystemError> {
        let layout: A1Layout = wright_a1_layout_v1();
        let v_ref = card.level_speed_mps.clamp(9.0, 20.0);
        let h_over_b_anchors = [0.12, 0.30, 1.00, 5.00];
        let mut foms = Vec::with_capacity(h_over_b_anchors.len());
        for &hb in &h_over_b_anchors {
            let point = WakeOperatingPoint {
                h_over_b: hb,
                pitch_rad: card.level_pitch_rad,
                roll_rad: 0.0,
                canard_rad: 0.0,
                warp_rad: 0.0,
                convection: 1.0,
            };
            let ground = CertifiedGround {
                z_m: hb * layout.span_b_m,
                certificate_slope: 0.0,
                certificate_rms_m: 0.0,
            };
            let lti = assemble_a1_lti(&layout, &point, &ground, v_ref, rho_kg_m3, 40)
                .map_err(|r| FlyerSystemError::AeroRefusal(format!("{}: {}", r.code, r.message)))?;
            foms.push(lti);
        }
        let refs: Vec<&fs_wing::rom::A1Lti> = foms.iter().collect();
        let red = reduce_shared(&refs)
            .map_err(|r| FlyerSystemError::AeroRefusal(format!("{}: {}", r.code, r.message)))?;
        let points = h_over_b_anchors
            .iter()
            .zip(&foms)
            .map(|(&hb, lti)| SchedulePoint {
                param: hb,
                sys: project(lti, &red.basis, red.order),
            })
            .collect();
        let rom = ScheduledRom::new(points)
            .map_err(|r| FlyerSystemError::AeroRefusal(format!("{}: {}", r.code, r.message)))?;

        let wing_arm_x_m = -0.25 * design.wing_chord_m - design.cg_m[0];
        let canard_arm_x_m = design.canard_x_le_m - 0.25 * design.canard_chord_m - design.cg_m[0];
        let ports = [
            PortSpec::power(
                sid("airframe_force"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                nz(3),
            )
            .expect("wake_lag.airframe_force"),
            PortSpec::power(
                sid("airframe_torque"),
                PortKind::RotationalTorqueAngularVelocity,
                PortRole::FlowIn,
                nz(3),
            )
            .expect("wake_lag.airframe_torque"),
            PortSpec::power(
                sid("wind"),
                PortKind::MechanicalForceVelocity,
                PortRole::FlowIn,
                nz(3),
            )
            .expect("wake_lag.wind"),
            PortSpec::heat(sid("heat"), PortRole::EffortIn).expect("wake_lag.heat"),
            PortSpec::signal_in(sid("canard_cmd"), nz(1)),
        ];
        Ok(Self {
            rom,
            span_b_m: layout.span_b_m,
            v_ref_mps: v_ref,
            wing_arm_x_m,
            canard_arm_x_m,
            reduction_digest: red.digest,
            ports,
        })
    }

    /// Underlying shared-basis [`ScheduledRom`] (exposed for direct library verification).
    #[must_use]
    pub const fn scheduled_rom(&self) -> &ScheduledRom {
        &self.rom
    }

    /// Content digest of the shared-basis rational-Krylov reduction.
    #[must_use]
    pub fn reduction_digest(&self) -> &str {
        &self.reduction_digest
    }

    /// Initial wake-lag state aligned with `card`.
    ///
    /// # Errors
    /// Returns [`FlyerSystemError::RigidBody`] on invalid initial orientation.
    pub fn initial_state(&self, card: &FlyerDynamicCard) -> Result<UnsteadyWakeLagState, FlyerSystemError> {
        let orientation =
            UnitQuaternion::from_axis_angle(Vec3::new(0.0, 1.0, 0.0), card.initial_pitch_rad)
                .map_err(|e| FlyerSystemError::RigidBody(e.to_string()))?;
        Ok(UnsteadyWakeLagState {
            pos_world_m: card.initial_pos_world_m,
            orientation,
            x_rom: vec![0.0; self.rom.order],
            initialized: false,
            last_delta_wing_lift_n: 0.0,
            last_delta_canard_lift_n: 0.0,
        })
    }

    fn eval_rom_step(
        sys: &ReducedLti,
        x0: &[f64],
        u: [f64; 2],
        dt_eff_s: f64,
        initialized: bool,
    ) -> Result<(Vec<f64>, [f64; 3]), FlyerSystemError> {
        let r = sys.order;
        // Steady-state equilibrium `x_eq = -A^{-1} B u` (also used to initialize tick 0
        // so steady trim starts with zero spurious startup transient).
        let mut a_eq = sys.a.clone();
        let mut rhs_eq = vec![0.0; r];
        for i in 0..r {
            rhs_eq[i] = -(sys.b[i * 2] * u[0] + sys.b[i * 2 + 1] * u[1]);
        }
        let x_eq = solve_small_dense(&mut a_eq, &mut rhs_eq, r)?;
        if !initialized {
            return Ok((x_eq, [0.0; 3]));
        }

        // Unconditionally stable implicit trapezoidal advance:
        // (I - 0.5 dt A) x1 = (I + 0.5 dt A) x0 + dt B u
        let half_dt = 0.5 * dt_eff_s;
        let mut lhs = vec![0.0; r * r];
        let mut rhs = vec![0.0; r];
        for i in 0..r {
            let mut ax0 = 0.0;
            for j in 0..r {
                let aij = sys.a[i * r + j];
                lhs[i * r + j] = if i == j { 1.0 - half_dt * aij } else { -half_dt * aij };
                ax0 += aij * x0[j];
            }
            rhs[i] = x0[i] + half_dt * ax0 + dt_eff_s * (sys.b[i * 2] * u[0] + sys.b[i * 2 + 1] * u[1]);
        }
        let x1 = solve_small_dense(&mut lhs, &mut rhs, r)?;

        // Pure unsteady lag decrement `Delta_y = C * (x_mid - x_eq)`:
        // identically zero whenever `x0 == x_eq` (steady flight).
        let mut delta_y = [0.0; 3];
        for o in 0..3 {
            let mut s = 0.0;
            for j in 0..r {
                let x_mid = 0.5 * (x0[j] + x1[j]);
                s += sys.c[o * r + j] * (x_mid - x_eq[j]);
            }
            delta_y[o] = s;
        }
        Ok((x1, delta_y))
    }
}

impl Component for UnsteadyWakeLagComponent {
    type State = UnsteadyWakeLagState;
    type Error = FlyerSystemError;

    fn ports(&self) -> &[PortSpec] {
        &self.ports
    }

    fn class(&self) -> Class {
        Class::Smooth
    }

    fn stored_energy_j(&self, _state: &Self::State) -> Result<f64, Self::Error> {
        Ok(0.0)
    }

    fn propose(
        &self,
        old: &Self::State,
        dt_s: f64,
        inputs: &[f64],
        new: &mut Self::State,
        outputs: &mut [f64],
        cx: &Cx<'_>,
    ) -> Result<Proposal, Self::Error> {
        check_step_and_inputs(dt_s, inputs, cx)?;
        let v_mid_w = [-inputs[0], -inputs[1], -inputs[2]];
        let omega_mid_b = [-inputs[3], -inputs[4], -inputs[5]];
        let wind_w = [inputs[6], inputs[7], inputs[8]];
        let t_amb_k = inputs[9];
        let delta_canard_rad = inputs[10];
        if !(t_amb_k > 0.0) {
            return Err(FlyerSystemError::InvalidTemperature(t_amb_k));
        }

        let x1 = v3_add(old.pos_world_m, v3_scale(v_mid_w, dt_s));
        let q1 = old
            .orientation
            .right_exp(to_vec3(v3_scale(omega_mid_b, dt_s)))
            .map_err(|e| FlyerSystemError::RigidBody(e.to_string()))?;

        let r_bar_mul = |u: [f64; 3]| -> [f64; 3] {
            let a = from_vec3(old.orientation.rotate_body_to_world(to_vec3(u)));
            let b = from_vec3(q1.rotate_body_to_world(to_vec3(u)));
            v3_scale(v3_add(a, b), 0.5)
        };
        let r_bar_t_mul = |w: [f64; 3]| -> [f64; 3] {
            let a = from_vec3(old.orientation.rotate_world_to_body(to_vec3(w)));
            let b = from_vec3(q1.rotate_world_to_body(to_vec3(w)));
            v3_scale(v3_add(a, b), 0.5)
        };

        let v_rel_w = v3_sub(v_mid_w, wind_w);
        let v_rel_b = r_bar_t_mul(v_rel_w);
        let speed = v3_norm(v_rel_b);
        let alpha_rad = if speed > 1.0 {
            v_rel_b[2].atan2(v_rel_b[0].max(0.5))
        } else {
            0.0
        };
        let h_m = (-0.5 * (old.pos_world_m[2] + x1[2])).max(0.0);
        let hb = (h_m / self.span_b_m).clamp(0.12, 5.0);
        let sys = self
            .rom
            .at(hb)
            .map_err(|r| FlyerSystemError::AeroRefusal(format!("{}: {}", r.code, r.message)))?;

        // Scale reduced-time evolution rate linearly with V / V_ref and dynamic pressure by
        // (V / V_ref)^2 so the scheduled linear wake model honors flight speed smoothly.
        let v_ratio = (speed / self.v_ref_mps).clamp(0.0, 2.5);
        let dt_eff = dt_s * v_ratio.max(0.05);
        let u_in = [delta_canard_rad, alpha_rad];
        let (x_next, delta_y_ref) =
            Self::eval_rom_step(&sys, &old.x_rom, u_in, dt_eff, old.initialized)?;

        let q_scale = v_ratio * v_ratio;
        let delta_wing_lift_n = delta_y_ref[0] * q_scale;
        let delta_canard_lift_n = delta_y_ref[1] * q_scale;
        let f_body = [0.0, 0.0, -(delta_wing_lift_n + delta_canard_lift_n)];
        let tau_pitch_nm =
            self.wing_arm_x_m * delta_wing_lift_n + self.canard_arm_x_m * delta_canard_lift_n;
        let tau_body = [0.0, tau_pitch_nm, 0.0];
        let f_world = r_bar_mul(f_body);

        // Galilean-invariant mechanical power absorbed from relative air motion:
        // Port power in = -(F_world · v_mid_w + tau_body · omega_mid_b) + F_world · wind_w
        //               = -(F_world · (v_mid_w - wind_w) + tau_body · omega_mid_b).
        let p_mech_in_w = -(v3_dot(f_world, v_rel_w) + v3_dot(tau_body, omega_mid_b));
        let (heat_out_w, dissipated_j, numerical_loss_j, entropy_j_k) = if p_mech_in_w >= 0.0 {
            let d_j = p_mech_in_w * dt_s;
            (-p_mech_in_w, d_j, 0.0, d_j / t_amb_k)
        } else {
            // Transient wake circulation lag can briefly return stored vortex energy into
            // the wing; book honestly as `numerical_loss_j` (never hidden as negative heat).
            (0.0, 0.0, p_mech_in_w * dt_s, 0.0)
        };

        outputs[0..3].copy_from_slice(&f_world);
        outputs[3..6].copy_from_slice(&tau_body);
        outputs[6..9].copy_from_slice(&f_world);
        outputs[9] = heat_out_w;

        new.pos_world_m = x1;
        new.orientation = q1;
        new.x_rom.clear();
        new.x_rom.extend_from_slice(&x_next);
        new.initialized = true;
        new.last_delta_wing_lift_n = delta_wing_lift_n;
        new.last_delta_canard_lift_n = delta_canard_lift_n;

        let p_scale = v3_norm(f_world) * (v3_norm(v_mid_w) + v3_norm(wind_w))
            + v3_norm(tau_body) * v3_norm(omega_mid_b)
            + p_mech_in_w.abs()
            + 1.0;

        Ok(Proposal::Step(Receipt {
            stored_change_j: 0.0,
            dissipated_j,
            numerical_loss_j,
            entropy_generated_j_per_k: entropy_j_k,
            energy_tolerance_j: 256.0 * f64::EPSILON * p_scale * dt_s + f64::MIN_POSITIVE,
            residual: 0.0,
            tolerance: 0.0,
        }))
    }
}

fn solve_small_dense(a: &mut [f64], b: &mut [f64], n: usize) -> Result<Vec<f64>, FlyerSystemError> {
    for col in 0..n {
        let mut piv = col;
        let mut max_v = a[col * n + col].abs();
        for row in (col + 1)..n {
            let v = a[row * n + col].abs();
            if v > max_v {
                max_v = v;
                piv = row;
            }
        }
        if !max_v.is_finite() || max_v < 1.0e-14 {
            return Err(FlyerSystemError::AeroRefusal(
                "singular wake ROM linear system".into(),
            ));
        }
        if piv != col {
            for k in col..n {
                a.swap(col * n + k, piv * n + k);
            }
            b.swap(col, piv);
        }
        let diag = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / diag;
            a[row * n + col] = 0.0;
            for k in (col + 1)..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            b[row] -= factor * b[col];
        }
    }
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let mut s = b[i];
        for j in (i + 1)..n {
            s -= a[i * n + j] * x[j];
        }
        let val = s / a[i * n + i];
        if !val.is_finite() {
            return Err(FlyerSystemError::AeroRefusal(
                "non-finite wake ROM solve".into(),
            ));
        }
        x[i] = val;
    }
    Ok(x)
}

// ============================================================================
// Item 4: Audit helper for `fs-wing::effect_owners` & `fs-flyer` mass build-up
// ============================================================================

/// Verify the registered Wright Flyer v1 aerodynamic effect-ownership record admits
/// cleanly with zero double-counting (noncirculatory owned solely by `AddedMassOnly`).
///
/// # Errors
/// Propagates [`fs_wing::effect_owners::AeroEffectOwners::admit`] refusals.
pub fn verify_aero_effect_owners_digest() -> Result<String, FlyerSystemError> {
    let admitted = fs_wing::effect_owners::wright_owners_v1()
        .admit()
        .map_err(|r| FlyerSystemError::InvalidCard(format!("{}: {}", r.code, r.message)))?;
    Ok(admitted.digest())
}
