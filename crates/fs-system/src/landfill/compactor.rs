//! A 56-tonne steel-wheeled compactor working a lift of waste.
//!
//! The machine is nine rigid bodies in one `fs_mbd` tree: the rear frame, the
//! rear axle that rocks under it, the front frame on its steering hinge, four
//! tipped wheels, the blade on its arms, and the crankshaft. The waste is
//! `fs_mbd::compressible_ground`. Diesel torque goes through a torque converter,
//! the gears and four open-differential shares to the wheels, and moves the
//! machine only as far as the waste pushes back on the tips. An operator model
//! chooses direction, throttle, steering and blade height. How deep the wheels
//! sink, how much they slip, how dense the waste gets, and the pressures and
//! fuel that takes are all results.
//!
//! `x` is forward, `y` left and `z` up. The base frame is the hinge axis at
//! the level the tips touch when the machine stands on hard ground.

mod controls;

use crate::elements::SignalLimiter;
use controls::OperatorLoop;
use fs_alloc::{ArenaConfig, ArenaPool};
use fs_exec::{Budget, CancelGate, Cx, ExecMode, StreamKey};
use fs_ga::{Mat3, Se3, So3, So3Tangent, Twist, Vec3, Wrench};
use fs_math::det;
use fs_mbd::articulated::motion::{
    FreeFloatingMotionError, FreeFloatingMotionLoads, FreeFloatingMotionState,
    step_free_floating_with_forcing,
};
use fs_mbd::articulated::{
    ArticulatedModel, BaseState, FreeFloatingBaseState, JointModel, Kinematics, Link,
    SpatialInertia, forward_kinematics,
};
use fs_mbd::compressible_ground::{
    CompressibleGround, CompressibleGroundCard, GroundGrid, LuggedRoller, RollerLug,
};
use fs_ports::component::Component;
use std::rc::Rc;

/// Largest time step accepted by the machine [s].
pub const MAX_STEP_S: f64 = 1.0 / 240.0;
const G: f64 = 9.806_65;
const DEG: f64 = core::f64::consts::PI / 180.0;
const RPM: f64 = core::f64::consts::TAU / 60.0;

/// Operating mass [kg]. Cat 836K specification sheet AEHQ7077: 55,927 kg.
pub const MASS_KG: f64 = 55_927.0;
/// Horizontal distance from the hinge to either axle [m].
pub const AXLE_X: f64 = 2.275;
/// Axle height on level hard ground [m].
pub const AXLE_Z: f64 = 1.0625;
/// Half the track width [m].
pub const TRACK_Y: f64 = 1.44;
/// Drum radius excluding the tips [m].
pub const DRUM_R: f64 = 0.885;
/// Radius to the lug tips [m].
pub const TIP_R: f64 = 1.0625;
/// Drum width along the axle [m].
pub const DRUM_W: f64 = 1.4;
/// Blade arm pivot, and the two ends of a lift cylinder as `(x, z)` [m].
const ARM: [f64; 2] = [1.2, 1.65];
const LIFT_ARM: [f64; 2] = [3.6, 1.0];
const LIFT_TOWER: [f64; 2] = [2.5, 2.95];
/// Steering cylinder pins on the rear and front frames as `(x, y)` [m].
const STEER_REAR: [f64; 2] = [-1.0, 0.474];
const STEER_FRONT: [f64; 2] = [0.5265, 0.5265];
/// Same sheet: articulation 43 degrees each way, rear axle oscillation 13 degrees.
const STEER_MAX: f64 = 43.0 * DEG;
const ROCK_MAX: f64 = 13.0 * DEG;
/// Same sheet: cylinder bores 127 and 137.9 mm, relief 24,100 kPa, pump 250 L/min.
/// The 76 mm steering rod is an estimate.
const STEER_BORE: f64 = 0.127;
const STEER_ROD: f64 = 0.076;
const LIFT_BORE: f64 = 0.137_9;
/// Hydraulic pressure limit [Pa].
pub const RELIEF_PA: f64 = 24.1e6;
const PUMP_M3_S: f64 = 0.250 / 60.0;
/// Final drive 17/67 planetary times an 11:37 bevel, then the transmission: a
/// 23:57 pair into the countershaft and a 25:71 or 37:59 pair out of it. The
/// teeth are chosen so that the machine makes the sheet's 6.2 and 10.9 km/h.
pub const FINAL_RATIO: f64 = 1.0 + 67.0 / 17.0;
/// Differential bevel gear reduction.
pub const BEVEL_RATIO: f64 = 37.0 / 11.0;
/// Transmission reduction in first and second gear.
pub const GEAR_RATIO: [f64; 2] = [57.0 / 23.0 * 71.0 / 25.0, 57.0 / 23.0 * 59.0 / 37.0];
/// Reverse goes into the countershaft by 22:52 through an idler, which makes it
/// a twentieth faster, as on the sheet.
pub const REVERSE: f64 = 52.0 / 22.0 / (57.0 / 23.0);
/// Losses in the gears, and the inertia of the converter's turbine and shafts
/// [kg m^2]: typical values, not this machine's.
const GEAR_EFFICIENCY: f64 = 0.88;
const TURBINE_INERTIA: f64 = 2.2;
/// 18.1 L engine [m^3].
const DISPLACEMENT: f64 = 0.018_1;
/// Indicated efficiency of a large direct-injection diesel, and its fuel [J/kg, kg/L].
const INDICATED: f64 = 0.46;
const FUEL_J_KG: f64 = 42.8e6;
const FUEL_KG_L: f64 = 0.835;

/// Link order. Each link after the root has one joint, so `link - 1` is its coordinate.
const REAR_AXLE: usize = 1;
const WHEELS: [usize; 4] = [2, 3, 5, 6];
const FRONT: usize = 4;
const BLADE: usize = 7;
const CRANK: usize = 8;
const JOINTS: usize = 8;

/// The rows of tips across the drum, as drawn: five rows of eight, 9 degrees apart in all.
#[must_use]
pub fn tips() -> Vec<RollerLug> {
    let mut lugs = Vec::with_capacity(40);
    for row in 0..5_u32 {
        let start = f64::from((row * 18) % 45);
        // The outer rows carry cross-shaped tips, the inner rows blades across the drum.
        // Half lengths are the bearing envelope of the cast tip with waste packed against it.
        let half_length_m = if row == 0 || row == 4 { 0.09 } else { 0.065 };
        for k in 0..8_u32 {
            lugs.push(RollerLug {
                angle_rad: (f64::from(k) * 45.0 + start) * DEG,
                lateral_m: (f64::from(row) - 2.0) * 0.285,
                tip_radius_m: TIP_R,
                half_length_m,
                half_width_m: 0.1,
            });
        }
    }
    lugs
}

/// Municipal waste as it leaves the truck. Loose density is 400 lb/yd3; the
/// compression ratio, cohesion and friction are mid-range published values for
/// fresh waste (Sowers 1973; Kavazanjian 2001); the reference stress is fitted
/// so that a layer spread by a dozer starts at that density.
#[must_use]
pub fn fresh_waste() -> CompressibleGroundCard {
    CompressibleGroundCard {
        loose_density_kg_m3: 237.0,
        reference_stress_pa: 700.0,
        compression_ratio: 0.23,
        recompression_ratio: 0.023,
        limiting_strain: 0.85,
        cohesion_pa: 15_000.0,
        friction_angle_rad: 36.0 * DEG,
        friction_drop_per_decade_rad: 5.0 * DEG,
        shear_modulus_m: 0.05,
        loss_s_per_m: 1.5,
    }
}

/// What the operator is asked to do.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Job {
    /// The lift: `x` from `-half_length` to `half_length`, lanes side by side [m].
    pub half_length_m: f64,
    /// Half-width of the waste bed across the lanes [m].
    pub half_width_m: f64,
    /// Loose thickness of a fresh lift [m].
    pub lift_m: f64,
    /// Rise of the working face along `x`, as a slope.
    pub grade: f64,
    /// Lane centres, worked one after another [m].
    pub lanes: [f64; 3],
    /// Number of traversals before moving to the next lane.
    pub passes: usize,
    /// Side of a ground column [m].
    pub cell_m: f64,
    /// Seed for the initial surface and successive fresh lifts.
    pub seed: u32,
}

impl Default for Job {
    fn default() -> Self {
        Self {
            half_length_m: 12.5,
            half_width_m: 5.4,
            lift_m: 0.6,
            grade: 0.0,
            lanes: [-1.5, 0.0, 1.5],
            passes: 4,
            cell_m: 0.1,
            seed: 7,
        }
    }
}

/// What the operator holds at the moment.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Hands {
    /// `1` forward, `-1` reverse, and how far that clutch has closed.
    direction: f64,
    clutch: f64,
    gear: usize,
    governor_rpm: f64,
    brake: f64,
    steer: f64,
    blade: f64,
}

/// Everything the page or a test reads at one instant.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Gauges {
    /// Engine speed [rpm].
    pub engine_rpm: f64,
    /// Engine torque after friction [N m].
    pub engine_torque_nm: f64,
    /// Torque converter output speed [rpm].
    pub turbine_rpm: f64,
    /// Torque delivered to the transmission [N m].
    pub shaft_torque_nm: f64,
    /// Volumetric fuel use [L/h].
    pub fuel_l_h: f64,
    /// Signed forward speed in the rear frame [m/s].
    pub speed_m_s: f64,
    /// Share of the wheels' surface speed lost at the ground.
    pub slip: f64,
    /// Vertical loads in rear-left, rear-right, front-left, front-right order [N].
    pub support_n: [f64; 4],
    /// Largest normal stress under any wheel [Pa].
    pub peak_stress_pa: f64,
    /// Magnitude of the steering pressure [Pa].
    pub steer_pa: f64,
    /// Pressure supporting the blade [Pa].
    pub lift_pa: f64,
    /// Completed traversals over all lanes.
    pub pass: usize,
    /// Current lane index, starting at zero.
    pub lane: usize,
    /// Current lift index, starting at zero.
    pub lift: usize,
    /// Net work at the crank since the start [J].
    pub engine_work_j: f64,
    /// Work of irreversible compression [J].
    pub compaction_work_j: f64,
    /// Work dissipated by sliding [J].
    pub shear_work_j: f64,
    /// Total mass of fuel burned [kg].
    pub fuel_kg: f64,
}

/// Lowered machine, deformable ground and sampled operator feedback.
pub struct Compactor {
    model: ArticulatedModel,
    state: FreeFloatingMotionState,
    ground: CompressibleGround,
    wheel: LuggedRoller,
    job: Job,
    operator: OperatorLoop,
    governor: SignalLimiter,
    relief: SignalLimiter,
    pool: Rc<ArenaPool>,
    gauges: Gauges,
    /// Angle of the drive shafts, from the turbine's speed [rad].
    pub shaft_rad: f64,
}

fn cross_box(m: f64, x: f64, y: f64, z: f64) -> Mat3 {
    let k = m / 12.0;
    Mat3 {
        m: [
            k * (y * y + z * z),
            0.0,
            0.0,
            0.0,
            k * (x * x + z * z),
            0.0,
            0.0,
            0.0,
            k * (x * x + y * y),
        ],
    }
}

fn at(x: f64, y: f64, z: f64) -> Result<Se3, String> {
    Se3::from_parts(So3::identity(), Vec3::new(x, y, z)).map_err(|e| e.to_string())
}

/// The machine. Masses of the parts are estimates that add up to the sheet's
/// operating mass; the wheels' comes from 40 mm of steel plus tips and drive.
fn machine() -> Result<ArticulatedModel, String> {
    let word = |e: fs_mbd::articulated::ArticulatedError| e.to_string();
    let hinge = |axis: Vec3| JointModel::revolute(axis, None).map_err(word);
    let (x, y, z) = (
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    );
    let wheel_mass = 4_100.0;
    let wheel = || {
        // A thick-walled drum: most of its mass sits near the shell.
        let (about, across) = (2_050.0, 1_560.0);
        SpatialInertia::new(
            wheel_mass,
            Vec3::default(),
            Mat3 {
                m: [across, 0.0, 0.0, 0.0, about, 0.0, 0.0, 0.0, across],
            },
        )
        .map_err(word)
    };
    // The turbine and shafts turn with all four wheels at once; each carries a quarter.
    let geared = GEAR_RATIO[0] * BEVEL_RATIO * FINAL_RATIO;
    let spin = |axis: Vec3| {
        JointModel::revolute(axis, None)
            .and_then(|j| j.with_armature(0.25 * TURBINE_INERTIA * geared * geared))
            .map_err(word)
    };
    let crank_mass = 260.0;
    let rear = 19_440.0;
    let axle = 2_400.0;
    let blade = 5_400.0;
    let front = MASS_KG - rear - crank_mass - axle - blade - 4.0 * wheel_mass;
    let body = |m: f64, c: Vec3, size: [f64; 3]| {
        SpatialInertia::new(m, c, cross_box(m, size[0], size[1], size[2])).map_err(word)
    };
    ArticulatedModel::new(vec![
        Link::new(
            "rear frame",
            None,
            Se3::identity(),
            JointModel::FIXED,
            body(rear, Vec3::new(-2.1, 0.0, 1.95), [4.6, 1.9, 1.7])?,
        ),
        Link::new(
            "rear axle",
            Some(0),
            at(-AXLE_X, 0.0, AXLE_Z)?,
            hinge(x)?,
            body(axle, Vec3::default(), [0.7, 2.2, 0.7])?,
        ),
        Link::new(
            "wheel rear left",
            Some(REAR_AXLE),
            at(0.0, TRACK_Y, 0.0)?,
            spin(y)?,
            wheel()?,
        ),
        Link::new(
            "wheel rear right",
            Some(REAR_AXLE),
            at(0.0, -TRACK_Y, 0.0)?,
            spin(y)?,
            wheel()?,
        ),
        Link::new(
            "front frame",
            Some(0),
            Se3::identity(),
            hinge(z)?,
            body(front, Vec3::new(1.75, 0.0, 1.4), [2.6, 1.7, 1.5])?,
        ),
        Link::new(
            "wheel front left",
            Some(FRONT),
            at(AXLE_X, TRACK_Y, AXLE_Z)?,
            spin(y)?,
            wheel()?,
        ),
        Link::new(
            "wheel front right",
            Some(FRONT),
            at(AXLE_X, -TRACK_Y, AXLE_Z)?,
            spin(y)?,
            wheel()?,
        ),
        Link::new(
            "blade",
            Some(FRONT),
            at(ARM[0], 0.0, ARM[1])?,
            hinge(y)?,
            body(blade, Vec3::new(2.65, 0.0, -0.6), [1.8, 4.6, 1.3])?,
        ),
        Link::new(
            "crankshaft",
            Some(0),
            at(-3.55, 0.0, 1.62)?,
            hinge(x)?,
            // Crank, flywheel and the converter's impeller with its oil.
            SpatialInertia::new(
                crank_mass,
                Vec3::default(),
                Mat3 {
                    m: [6.2, 0.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.0, 30.0],
                },
            )
            .map_err(word)?,
        ),
    ])
    .map_err(word)
}

/// Full-throttle torque at the flywheel [N m]. The sheet gives 3,085 N m at
/// 1,300 rpm, 419 kW gross and a 2,120 rpm high idle; the curve between is a
/// smooth one through those points.
#[must_use]
pub fn full_torque_nm(rpm: f64) -> f64 {
    const CURVE: [[f64; 2]; 9] = [
        [600.0, 1_500.0],
        [900.0, 2_350.0],
        [1_100.0, 2_880.0],
        [1_300.0, 3_085.0],
        [1_500.0, 2_640.0],
        [1_700.0, 2_354.0],
        [1_900.0, 2_106.0],
        [2_000.0, 1_850.0],
        [2_120.0, 0.0],
    ];
    if rpm <= CURVE[0][0] {
        return CURVE[0][1] * (rpm / CURVE[0][0]).max(0.0);
    }
    for pair in CURVE.windows(2) {
        let ([a, ta], [b, tb]) = (pair[0], pair[1]);
        if rpm <= b {
            return ta + (tb - ta) * (rpm - a) / (b - a);
        }
    }
    0.0
}

/// Motoring torque of the engine [N m]: friction, pumps and fan at 1.2 bar plus
/// 0.85 bar for every 1,000 rpm of mean effective pressure (Heywood 1988, ch. 13).
fn drag_nm(rpm: f64) -> f64 {
    (1.2e5 + 85.0 * rpm.abs()) * DISPLACEMENT / (4.0 * core::f64::consts::PI)
}

/// Impeller and turbine torque of a single-stage torque converter [N m], from
/// the impeller's speed and the ratio of turbine to impeller speed. Typical
/// shape for this class: 2.2 to 1 at stall, coupling at 0.88. The capacity is
/// fitted so that full throttle stalls near 1,600 rpm.
#[must_use]
pub fn converter(impeller_rad_s: f64, ratio: f64) -> [f64; 2] {
    let capacity = 0.095 * impeller_rad_s * impeller_rad_s.abs();
    let fill = if ratio <= 0.6 {
        1.0
    } else if ratio <= 1.0 {
        let u = (ratio - 0.6) / 0.4;
        1.0 - u * u
    } else {
        (5.0 * (1.0 - ratio)).max(-1.0)
    };
    let gain = (2.2 - (1.2 / 0.88) * ratio).clamp(1.0, 2.8);
    [capacity * fill, capacity * fill * gain]
}

fn turn(p: [f64; 2], a: f64) -> [f64; 2] {
    let (s, c) = (det::sin(a), det::cos(a));
    [p[0] * c - p[1] * s, p[0] * s + p[1] * c]
}

/// Lever arm of a cylinder about the origin between a fixed pin and one that
/// turns with the joint: how much it lengthens for each radian [m].
fn lever(fixed: [f64; 2], moving: [f64; 2]) -> f64 {
    let d = [moving[0] - fixed[0], moving[1] - fixed[1]];
    let length = det::sqrt(d[0] * d[0] + d[1] * d[1]).max(1.0e-9);
    (moving[1] * -d[0] + moving[0] * d[1]) / length
}

/// Hinge moment per pascal of the two steering cylinders at an angle [m^3],
/// turning the front frame left or right. One pushes on its full bore while the
/// other pulls on its rod side.
fn steer_reach(angle: f64, to_left: bool) -> f64 {
    let quarter = core::f64::consts::FRAC_PI_4;
    let full = quarter * STEER_BORE * STEER_BORE;
    let ring = full - quarter * STEER_ROD * STEER_ROD;
    let left = lever(STEER_REAR, turn(STEER_FRONT, angle)).abs();
    let right = lever(
        [STEER_REAR[0], -STEER_REAR[1]],
        turn([STEER_FRONT[0], -STEER_FRONT[1]], angle),
    )
    .abs();
    if to_left {
        full * right + ring * left
    } else {
        full * left + ring * right
    }
}

/// Lifting moment per pascal of the pair of blade cylinders, whose joint angle
/// is positive with the blade lowered [m^3]. They lift on their rod ends.
fn lift_reach(angle: f64) -> f64 {
    let quarter = core::f64::consts::FRAC_PI_4;
    let area = 2.0 * quarter * (LIFT_BORE * LIFT_BORE - 0.09 * 0.09);
    let pin = turn(
        [LIFT_ARM[0] - ARM[0], LIFT_ARM[1] - ARM[1]],
        // In the x-z plane a turn about +y takes +x towards -z.
        -angle,
    );
    area * lever([LIFT_TOWER[0] - ARM[0], LIFT_TOWER[1] - ARM[1]], pin).abs()
}

/// Loose, lumpy ground: bags and boxes stand a few centimetres proud.
fn lumps(seed: u32) -> impl Fn(f64, f64) -> f64 {
    let hash = move |i: i64, j: i64| {
        let mut h = (i as u64)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add((j as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f))
            ^ u64::from(seed);
        h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((h ^ (h >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    };
    let smooth = move |x: f64, y: f64| {
        let (i, j) = (x.floor(), y.floor());
        let ease = |t: f64| t * t * (3.0 - 2.0 * t);
        let (u, v) = (ease(x - i), ease(y - j));
        let (i, j) = (i as i64, j as i64);
        let row = |j: i64| hash(i, j) + (hash(i + 1, j) - hash(i, j)) * u;
        row(j) + (row(j + 1) - row(j)) * v
    };
    move |x, y| smooth(x / 0.9, y / 0.9) + 0.5 * smooth(x / 0.37 + 31.0, y / 0.37 + 17.0) - 0.75
}

impl Compactor {
    /// Park the machine at the start of its first lane, on a fresh lift.
    ///
    /// # Errors
    /// FrankenSim's own refusal, in words.
    pub fn new(job: Job) -> Result<Self, String> {
        if job.passes == 0 || !(0.05..=0.5).contains(&job.cell_m) || !(job.lift_m > 0.1) {
            return Err(
                "a job needs passes, a lift thicker than 0.1 m and cells of 0.05 to 0.5 m".into(),
            );
        }
        let cells = [
            (2.0 * job.half_length_m / job.cell_m).round() as usize,
            (2.0 * job.half_width_m / job.cell_m).round() as usize,
        ];
        let ground = CompressibleGround::new(
            fresh_waste(),
            GroundGrid {
                origin_m: [-job.half_length_m, -job.half_width_m],
                cell_m: job.cell_m,
                cells,
            },
            |x, _| job.grade * x,
            Self::spread(&job, 0),
        )
        .map_err(|e| e.to_string())?;
        let start = [-Self::run_m(&job), job.lanes[0]];
        let level = at(start[0], start[1], job.grade * start[0] + 0.62 * job.lift_m)?;
        let pitch = So3::exp(So3Tangent {
            angular: Vec3::new(0.0, -det::atan(job.grade), 0.0),
        })
        .map_err(|e| e.to_string())?;
        let pose = Se3::from_parts(pitch, level.translation()).map_err(|e| e.to_string())?;
        let mut joint_velocity = vec![0.0; JOINTS];
        joint_velocity[CRANK - 1] = 1_000.0 * RPM;
        let mut joint_position = vec![0.0; JOINTS];
        joint_position[BLADE - 1] = Self::CARRY;
        Ok(Self {
            model: machine()?,
            state: FreeFloatingMotionState {
                base: FreeFloatingBaseState::stationary(pose),
                joint_position,
                joint_velocity,
            },
            ground,
            wheel: LuggedRoller::new(DRUM_R, DRUM_W, tips()).map_err(|e| e.to_string())?,
            operator: OperatorLoop::lower(job)?,
            governor: SignalLimiter::new(vec![0.0], vec![1.0]).map_err(|e| e.to_string())?,
            relief: SignalLimiter::new(
                vec![-RELIEF_PA, -RELIEF_PA],
                vec![RELIEF_PA, 0.3 * RELIEF_PA],
            )
            .map_err(|e| e.to_string())?,
            pool: Rc::new(ArenaPool::new(ArenaConfig::default())),
            job,
            gauges: Gauges::default(),
            shaft_rad: 0.0,
        })
    }

    /// Blade angle while travelling: up and clear of the waste.
    const CARRY: f64 = -0.30;

    /// How far the hinge goes either way of the middle of the lift [m].
    fn run_m(job: &Job) -> f64 {
        job.half_length_m - AXLE_X - 1.6
    }

    /// Loose thickness of a lift: full in the middle, feathered at its ends.
    fn spread(job: &Job, lift: u32) -> impl FnMut(f64, f64) -> f64 + use<> {
        let (long, thick) = (job.half_length_m, job.lift_m);
        let bumpy = lumps(job.seed.wrapping_add(lift.wrapping_mul(97)));
        move |x, y| {
            let end = ((long - x.abs()) / 4.0).clamp(0.0, 1.0);
            thick * (0.35 + 0.65 * end * end * (3.0 - 2.0 * end)) * (1.0 + 0.16 * bumpy(x, y))
        }
    }

    /// Read the last accepted mechanical measurements and work totals.
    #[must_use]
    pub fn gauges(&self) -> &Gauges {
        &self.gauges
    }
    /// Deformable bed after the last accepted tick.
    #[must_use]
    pub fn ground(&self) -> &CompressibleGround {
        &self.ground
    }
    /// Job used to lower this machine.
    #[must_use]
    pub fn job(&self) -> &Job {
        &self.job
    }
    /// Base pose, then the eight joint angles in link order.
    #[must_use]
    pub fn pose(&self) -> (Se3, &[f64]) {
        (self.state.base.world_from_base, &self.state.joint_position)
    }

    fn kinematics(
        model: &ArticulatedModel,
        s: &FreeFloatingMotionState,
    ) -> Result<Kinematics, FreeFloatingMotionError> {
        forward_kinematics(
            model,
            BaseState::prescribed(s.base.world_from_base, s.base.twist_body, Twist::zero()),
            &s.joint_position,
            &s.joint_velocity,
        )
        .map_err(FreeFloatingMotionError::Dynamics)
    }

    fn feedback(&self) -> Result<[f64; 7], String> {
        let seen = Self::kinematics(&self.model, &self.state).map_err(|e| e.to_string())?;
        let heading = |link: usize| {
            let pose = &seen.world_from_link[link];
            let ahead = pose.rotation().matrix().apply(Vec3::new(1.0, 0.0, 0.0));
            det::atan2(ahead.y, ahead.x)
        };
        let hinge = seen.world_from_link[0].translation();
        Ok([
            hinge.x,
            hinge.y,
            heading(0),
            heading(FRONT),
            self.state.base.twist_body.linear.x,
            self.state.joint_position[FRONT - 1],
            self.gauges.engine_rpm,
        ])
    }

    /// Advance by one step of `dt` seconds. A 240th of a second or less.
    ///
    /// # Errors
    /// FrankenSim's own refusal, in words.
    pub fn step(&mut self, dt: f64) -> Result<(), String> {
        let key = StreamKey {
            seed: u64::from(self.job.seed),
            kernel_id: 0x524f4c4c,
            tile: 0,
            iteration: self.operator.system.steps(),
        };
        let gate = CancelGate::new_clock_free();
        Rc::clone(&self.pool).scope(|arena| {
            self.advance(
                dt,
                &Cx::new(&gate, arena, key, Budget::INFINITE, ExecMode::Deterministic),
            )
        })
    }

    /// Advance a single mechanical interval in the caller's execution scope.
    pub fn advance(&mut self, dt: f64, cx: &Cx<'_>) -> Result<(), String> {
        if !dt.is_finite() || dt < 0.0 {
            return Err("elapsed seconds must be finite and nonnegative".into());
        }
        if dt > MAX_STEP_S {
            return Err("a compactor step cannot exceed 1/240 second".into());
        }
        if dt == 0.0 {
            return Ok(());
        }
        cx.checkpoint().map_err(|_| "compactor cancelled")?;
        let feedback = self.feedback()?;
        let saved = self
            .operator
            .system
            .checkpoint()
            .map_err(|e| e.to_string())?;
        let control = self.operator.advance(feedback, dt, cx)?;
        let result = self.apply(control, feedback[4], dt, cx);
        if result.is_err() {
            self.operator
                .system
                .restore(&saved)
                .map_err(|e| e.to_string())?;
        }
        result
    }

    fn apply(
        &mut self,
        control: controls::Controls,
        speed: f64,
        dt: f64,
        cx: &Cx<'_>,
    ) -> Result<(), String> {
        let hands = control.hands;
        let into = if hands.direction < 0.0 { REVERSE } else { 1.0 };
        let geared = into * GEAR_RATIO[hands.gear.min(1)] * BEVEL_RATIO * FINAL_RATIO;
        // Stage a new lift only on the transition, with the same prescribed
        // relocation used when the machine stands clear during spreading.
        let mut fresh = None;
        let mut raised = None;
        if control.lift != self.gauges.lift {
            let mut bed = self.ground.clone();
            bed.lay(Self::spread(&self.job, control.lift as u32))
                .map_err(|e| e.to_string())?;
            let mut state = self.state.clone();
            let pose = state.base.world_from_base;
            let offset = Vec3::new(0.0, 0.0, 0.55 * self.job.lift_m);
            state.base.world_from_base =
                Se3::from_parts(pose.rotation(), pose.translation() + offset)
                    .map_err(|e| e.to_string())?;
            raised = Some(state);
            fresh = Some(bed);
        }
        let model = &self.model;
        let ground = fresh.as_mut().unwrap_or(&mut self.ground);
        let wheel = &self.wheel;
        let mut now = Gauges {
            speed_m_s: speed,
            pass: control.pass,
            lane: control.lane,
            lift: control.lift,
            ..self.gauges
        };
        let still = vec![Wrench::default(); model.link_count()];
        let idle = [0.0; JOINTS];
        let mut worst = None;
        let step = step_free_floating_with_forcing(
            model,
            raised.as_ref().unwrap_or(&self.state),
            FreeFloatingMotionLoads {
                generalized_force: &idle,
                external_body_wrench: &still,
                gravity_world: Vec3::new(0.0, 0.0, -G),
            },
            dt,
            |elapsed, s, push, effort| {
                let seen = Self::kinematics(model, s)?;
                now.peak_stress_pa = 0.0;
                let mut rolling = 0.0;
                for (k, &link) in WHEELS.iter().enumerate() {
                    let load = ground
                        .load(
                            wheel,
                            &seen.world_from_link[link],
                            &seen.body_twist[link],
                            elapsed,
                        )
                        .map_err(|e| {
                            worst = Some(e.to_string());
                            FreeFloatingMotionError::InvalidLoad("ground")
                        })?;
                    push[link] = load.wrench_body;
                    now.support_n[k] = load.support_n;
                    now.peak_stress_pa = now.peak_stress_pa.max(load.peak_stress_pa);
                    rolling += 0.25 * s.joint_velocity[link - 1];
                }
                // Engine, converter, gears.
                let crank = s.joint_velocity[CRANK - 1];
                let rpm = crank / RPM;
                let drag = drag_nm(rpm);
                let full = full_torque_nm(rpm);
                // A droop governor: full fuel 90 rpm below the speed it is set to hold.
                let mut fuel_command = [0.0];
                self.governor
                    .propose(
                        &(),
                        dt,
                        &[(hands.governor_rpm + 45.0 - rpm) / 90.0],
                        &mut (),
                        &mut fuel_command,
                        cx,
                    )
                    .map_err(|_| FreeFloatingMotionError::InvalidLoad("fuel command"))?;
                let fuel = fuel_command[0];
                let torque = fuel * (full + drag) - drag;
                let turbine = rolling * geared * hands.direction;
                let [impeller, out] = if crank > 1.0 {
                    converter(crank, turbine / crank)
                } else {
                    [0.0; 2]
                };
                let (impeller, out) = (hands.clutch * impeller, hands.clutch * out);
                let gears = if out * turbine >= 0.0 {
                    GEAR_EFFICIENCY
                } else {
                    1.0 / GEAR_EFFICIENCY
                };
                effort[CRANK - 1] = torque - impeller;
                for &link in &WHEELS {
                    let spin = s.joint_velocity[link - 1];
                    // Open differentials give every wheel the same share.
                    effort[link - 1] = 0.25 * out * gears * geared * hands.direction
                        - hands.brake * 60_000.0 * det::tanh(spin / 0.03);
                }
                now.engine_rpm = rpm;
                now.engine_torque_nm = torque;
                now.turbine_rpm = turbine / RPM;
                now.shaft_torque_nm = out;
                let burnt = (torque + drag).max(0.0) * crank / (INDICATED * FUEL_J_KG);
                now.fuel_l_h = burnt / FUEL_KG_L * 3_600.0;
                // Steering cylinders push until the hinge is where the operator holds it.
                let (angle, rate) = (s.joint_position[FRONT - 1], s.joint_velocity[FRONT - 1]);
                let turning = 4.0e6 * (hands.steer - angle) - 9.0e5 * rate;
                let steering = steer_reach(angle, turning > 0.0).max(1.0e-4);
                let (angle, rate) = (s.joint_position[BLADE - 1], s.joint_velocity[BLADE - 1]);
                let lifting = lift_reach(angle).max(1.0e-4);
                let holding = 6.0e6 * (hands.blade - angle) - 5.0e5 * rate;
                let demand = [turning / steering, holding / lifting];
                let mut pressure = [0.0; 2];
                self.relief
                    .propose(&(), dt, &demand, &mut (), &mut pressure, cx)
                    .map_err(|_| FreeFloatingMotionError::InvalidLoad("hydraulic relief"))?;
                // Avoid a divide/multiply round trip while the relief valve is shut.
                effort[FRONT - 1] = if pressure[0] == demand[0] {
                    turning
                } else {
                    pressure[0] * steering
                };
                effort[BLADE - 1] = if pressure[1] == demand[1] {
                    holding
                } else {
                    pressure[1] * lifting
                };
                now.steer_pa = effort[FRONT - 1].abs() / steering;
                now.lift_pa = (-effort[BLADE - 1]).max(0.0) / lifting;
                // Rubber stops at the end of the rear axle's swing.
                let (angle, rate) = (
                    s.joint_position[REAR_AXLE - 1],
                    s.joint_velocity[REAR_AXLE - 1],
                );
                let past = angle.abs() - ROCK_MAX;
                if past > 0.0 {
                    effort[REAR_AXLE - 1] = -(2.0e7 * past * angle.signum() + 4.0e5 * rate);
                }
                Ok(())
            },
            || cx.checkpoint().is_err(),
        );
        let step = match step {
            Ok(step) => step,
            Err(e) => return Err(worst.unwrap_or_else(|| e.to_string())),
        };
        let seen = Self::kinematics(&self.model, &step.state_after).map_err(|e| e.to_string())?;
        // Trial poses need not include the final pose. Validate all four
        // stances before the first irreversible change to a column. The
        // owner's read-only load and commit share the same stance check.
        for &link in &WHEELS {
            ground
                .load(
                    wheel,
                    &seen.world_from_link[link],
                    &seen.body_twist[link],
                    dt,
                )
                .map_err(|e| e.to_string())?;
        }
        cx.checkpoint().map_err(|_| "compactor cancelled")?;
        let mut surface = 0.0;
        for &link in &WHEELS {
            let done = ground
                .commit(
                    &self.wheel,
                    &seen.world_from_link[link],
                    &seen.body_twist[link],
                    dt,
                )
                .map_err(|e| e.to_string())?;
            now.compaction_work_j += done.compaction_work_j;
            now.shear_work_j += done.shear_work_j;
            surface += 0.25 * step.state_after.joint_velocity[link - 1] * TIP_R;
        }
        ground.finish_step();
        self.state = step.state_after;
        if let Some(bed) = fresh {
            self.ground = bed;
        }
        now.slip = if surface.abs() > 0.15 {
            (1.0 - now.speed_m_s / surface).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let crank = now.engine_rpm * RPM;
        now.engine_work_j += now.engine_torque_nm * crank * dt;
        now.fuel_kg += now.fuel_l_h * FUEL_KG_L / 3_600.0 * dt;
        self.gauges = now;
        self.shaft_rad +=
            now.turbine_rpm * RPM / geared * hands.direction * BEVEL_RATIO * FINAL_RATIO * dt;
        // Whole turns of the crank are dropped so that its angle keeps its digits.
        let crank = &mut self.state.joint_position[CRANK - 1];
        *crank %= 2.0 * core::f64::consts::TAU;
        Ok(())
    }

    /// Mean density under a lane, away from its ends [kg/m^3].
    #[must_use]
    pub fn lane_density(&self, lane: usize) -> f64 {
        let y = self.job.lanes[lane.min(2)] + TRACK_Y;
        let x = self.job.half_length_m - 5.0;
        let half = 0.5 * DRUM_W;
        self.ground
            .mean_density_kg_m3([-x, y - half, x, y + half])
            .unwrap_or(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f64 = MAX_STEP_S;

    fn one_lane(passes: usize) -> Compactor {
        Compactor::new(Job {
            lanes: [0.0; 3],
            passes,
            ..Job::default()
        })
        .unwrap()
    }

    #[test]
    fn invalid_steps_leave_the_controls_alone() {
        let mut m = one_lane(4);
        let before = m.operator.controls();
        for dt in [-DT, f64::NAN, f64::INFINITY, 2.0 * DT] {
            assert!(m.step(dt).is_err());
        }
        m.step(0.0).unwrap();
        assert_eq!(m.operator.controls(), before);
        m.step(DT).unwrap();
    }

    #[test]
    fn a_rejected_wheel_pose_rewinds_the_operator_before_retry() {
        let mut m = one_lane(4);
        // A drum on its end has no defined rolling direction. The operator
        // has already advanced when the ground owner refuses the first load.
        m.state.joint_position[REAR_AXLE - 1] = std::f64::consts::FRAC_PI_2;
        let density = m.lane_density(0);
        let before = m.operator.controls();
        assert!(m.step(DT).is_err());
        assert_eq!(m.operator.system.steps(), 0);
        assert_eq!(m.operator.controls(), before);
        assert_eq!(m.lane_density(0), density);
        assert_eq!(*m.gauges(), Gauges::default());
        m.state.joint_position[REAR_AXLE - 1] = 0.0;
        m.step(DT).unwrap();
        assert_eq!(m.operator.system.steps(), 1);
        let mut fresh = one_lane(4);
        fresh.step(DT).unwrap();
        assert_eq!(m.gauges(), fresh.gauges());
        assert_eq!(m.pose(), fresh.pose());
    }

    /// Standing still, the waste carries the machine's weight and no more. The
    /// lift cylinders hold the blade well inside the relief pressure.
    #[test]
    fn the_waste_carries_the_weight() {
        let mut m = one_lane(4);
        let mut mean = [0.0; 4];
        let mut rear_nm = [0.0; 2];
        let steps = (1.4 / DT) as usize;
        for k in 0..steps {
            m.step(DT).unwrap();
            if k >= steps - 60 {
                for (a, b) in mean.iter_mut().zip(m.gauges().support_n) {
                    *a += b / 60.0;
                }
                // The staggered tips can shift both centres of pressure to
                // the same side of their drum centres. A free axle balances
                // moments about its pivot even when the normal loads differ.
                let seen = Compactor::kinematics(&m.model, &m.state).unwrap();
                let pivot = seen.world_from_link[REAR_AXLE];
                let axis = pivot.rotation().matrix().apply(Vec3::new(1.0, 0.0, 0.0));
                for (moment, link) in rear_nm.iter_mut().zip(WHEELS) {
                    let wheel = seen.world_from_link[link];
                    let load = m
                        .ground
                        .load(&m.wheel, &wheel, &seen.body_twist[link], 0.0)
                        .unwrap();
                    let arm = wheel.translation() - pivot.translation();
                    let torque = wheel.rotation().matrix().apply(load.wrench_body.torque);
                    *moment += axis.dot(arm.cross(load.force_world_n) + torque) / 60.0;
                }
            }
        }
        let total: f64 = mean.iter().sum();
        println!(
            "wheels {mean:.0?} N, blade held at {:.1} MPa, sunk {:.3} m",
            m.gauges().lift_pa / 1e6,
            m.job.lift_m - m.pose().0.translation().z
        );
        assert!((total / (MASS_KG * G) - 1.0).abs() < 0.02, "{total}");
        assert!(mean.iter().all(|&n| n > 0.0), "{mean:?}");
        assert!(rear_nm[0] > 0.0 && rear_nm[1] < 0.0, "{rear_nm:?}");
        assert!((rear_nm[0] / -rear_nm[1] - 1.0).abs() < 0.02, "{rear_nm:?}");
        assert!(m.gauges().lift_pa > 2.0e6 && m.gauges().lift_pa < RELIEF_PA);
    }

    /// Work a lane four times. Each pass leaves it denser than the last by
    /// less, the wheels slip but do not spin, and the engine pays for the waste
    /// it squeezes.
    #[test]
    fn each_pass_packs_the_lane_by_less() {
        let mut m = one_lane(8);
        let mut seen = vec![m.lane_density(0)];
        let mut slips = Vec::new();
        let mut fastest = 0.0_f64;
        let clock = std::time::Instant::now();
        let mut steps = 0_u32;
        while m.gauges().pass < 4 {
            let before = m.gauges().pass;
            m.step(DT).unwrap();
            steps += 1;
            let g = *m.gauges();
            if g.speed_m_s.abs() > 1.0 {
                slips.push(g.slip);
            }
            fastest = fastest.max(g.speed_m_s.abs());
            if g.pass != before {
                seen.push(m.lane_density(0));
                println!(
                    "pass {}: {:.0} kg/m3 after {:.1} s, {:.0} L/h, peak {:.0} kPa",
                    g.pass,
                    m.lane_density(0),
                    f64::from(steps) * DT,
                    g.fuel_kg / FUEL_KG_L / (f64::from(steps) * DT) * 3_600.0,
                    g.peak_stress_pa / 1e3
                );
            }
            assert!(steps < 60_000, "the machine is stuck: {g:?}");
        }
        let g = m.gauges();
        let slip = slips.iter().sum::<f64>() / slips.len() as f64;
        println!(
            "fastest {:.2} km/h, mean slip {:.3}, engine {:.2} MJ, squeezed {:.2} MJ, sheared {:.2} MJ, {:.2} ms a 60th",
            fastest * 3.6,
            slip,
            g.engine_work_j / 1e6,
            g.compaction_work_j / 1e6,
            g.shear_work_j / 1e6,
            clock.elapsed().as_secs_f64() * 1e3 / f64::from(steps) * 4.0
        );
        for w in seen.windows(2) {
            assert!(w[1] > w[0], "{seen:?}");
        }
        assert!(seen[2] - seen[1] < seen[1] - seen[0], "{seen:?}");
        assert!(seen[4] - seen[3] < seen[2] - seen[1], "{seen:?}");
        assert!(slip > 0.0 && slip < 0.5);
        assert!(g.engine_work_j > g.compaction_work_j + g.shear_work_j);
        let place = m.pose().0.translation();
        assert!(place.y.abs() < 0.5, "wandered to {place:?}");
    }

    /// The converter multiplies torque only by slipping: it never gives out
    /// more power than it takes, and full throttle at stall holds the engine
    /// near the speed the capacity was fitted to.
    #[test]
    fn the_converter_never_makes_power() {
        for k in 0..=100 {
            let ratio = f64::from(k) / 100.0;
            let [taken, given] = converter(190.0, ratio);
            assert!(given * ratio <= taken + 1e-9, "at {ratio}");
        }
        let stall = (900..2_100)
            .find(|&rpm| converter(f64::from(rpm) * RPM, 0.0)[0] > full_torque_nm(f64::from(rpm)))
            .unwrap();
        println!("stalls at {stall} rpm");
        assert!((1_450..1_800).contains(&stall));
    }
}
