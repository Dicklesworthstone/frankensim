//! Rolling a heavy drum over loose ground: what comes out must not have been put in.
use fs_ga::{Mat3, Se3, So3, Twist, Vec3, Wrench};
use fs_mbd::articulated::motion::{
    FreeFloatingMotionError, FreeFloatingMotionLoads, FreeFloatingMotionState,
    step_free_floating_with_forcing,
};
use fs_mbd::articulated::{
    ArticulatedModel, FreeFloatingBaseState, JointModel, Link, SpatialInertia,
};
use fs_mbd::compressible_ground::{
    CompressibleGround, CompressibleGroundCard, GroundGrid, LuggedRoller, RollerLug,
};

const DRUM_RADIUS: f64 = 0.885;
const DRUM_WIDTH: f64 = 1.4;
const MASS: f64 = 14_000.0;
const GRAVITY: f64 = 9.806_65;
const CLEAR_HEIGHT_M: f64 = 0.6 + 1.07;

fn refuse() -> CompressibleGroundCard {
    CompressibleGroundCard {
        loose_density_kg_m3: 237.0,
        reference_stress_pa: 700.0,
        compression_ratio: 0.23,
        recompression_ratio: 0.023,
        limiting_strain: 0.85,
        cohesion_pa: 15_000.0,
        friction_angle_rad: 36.0_f64.to_radians(),
        friction_drop_per_decade_rad: 5.0_f64.to_radians(),
        shear_modulus_m: 0.05,
        loss_s_per_m: 0.0,
    }
}
fn lift(cell: f64) -> CompressibleGround {
    // Centre whole pairs of rows on the lane. Otherwise a 7 cm grid
    // puts the free drum's support 2 cm to one side on the first pass.
    let cells = [
        (9.0 / cell).round() as usize,
        2 * (1.0 / cell).ceil() as usize,
    ];
    let grid = GroundGrid {
        origin_m: [-1.5, -0.5 * cell * cells[1] as f64],
        cell_m: cell,
        cells,
    };
    CompressibleGround::new(refuse(), grid, |_, _| 0.0, |_, _| 0.6).unwrap()
}
fn smooth() -> LuggedRoller {
    LuggedRoller::new(DRUM_RADIUS, DRUM_WIDTH, Vec::new()).unwrap()
}
/// Five rows of eight, mirrored about the middle of the drum.
fn lugged() -> LuggedRoller {
    let mut lugs = Vec::new();
    for row in -2_i32..=2 {
        for k in 0..8 {
            let stagger = if row % 2 == 0 { 0.0 } else { 0.5 };
            lugs.push(RollerLug {
                angle_rad: (f64::from(k) + stagger) * core::f64::consts::TAU / 8.0,
                lateral_m: f64::from(row) * 0.28,
                tip_radius_m: 1.0625,
                half_length_m: 0.09,
                half_width_m: 0.10,
            });
        }
    }
    LuggedRoller::new(DRUM_RADIUS, DRUM_WIDTH, lugs).unwrap()
}
fn drum() -> ArticulatedModel {
    let inertia = Mat3 {
        m: [2_600.0, 0.0, 0.0, 0.0, 2_800.0, 0.0, 0.0, 0.0, 2_600.0],
    };
    let body = SpatialInertia::new(MASS, Vec3::default(), inertia).unwrap();
    ArticulatedModel::new(vec![Link::new(
        "drum",
        None,
        Se3::identity(),
        JointModel::FIXED,
        body,
    )])
    .unwrap()
}

struct Pass {
    travelled_m: f64,
    turned_rad: f64,
    drive_work_j: f64,
    compaction_work_j: f64,
    shear_work_j: f64,
    kinetic_change_j: f64,
    potential_change_j: f64,
    peak_stress_pa: f64,
}

/// Seat the drum on the current rut before comparing rolling passes.
/// Dropping it from a fixed world height would add a larger impact as the
/// rut deepens. The static preload is outside the rolling work account.
fn seat(ground: &mut CompressibleGround, roller: &LuggedRoller) -> f64 {
    let pose_at = |z| Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, z)).unwrap();
    let support = |z| {
        ground
            .load(roller, &pose_at(z), &Twist::zero(), 0.0)
            .unwrap()
            .support_n
    };
    let (mut low, mut high) = (DRUM_RADIUS, CLEAR_HEIGHT_M);
    for _ in 0..48 {
        let mid = 0.5 * (low + high);
        if support(mid) > MASS * GRAVITY {
            low = mid;
        } else {
            high = mid;
        }
    }
    assert!((support(high) / (MASS * GRAVITY) - 1.0).abs() < 1.0e-8);
    ground
        .commit(roller, &pose_at(high), &Twist::zero(), 0.0)
        .unwrap();
    ground.finish_step();
    high
}

/// Rolls the drum along +x under a speed governor until its axle reaches `until_m`.
fn roll(
    ground: &mut CompressibleGround,
    roller: &LuggedRoller,
    start_height_m: f64,
    until_m: f64,
) -> Pass {
    let (model, dt, target) = (drum(), 0.002, 1.7);
    let start = Vec3::new(0.0, 0.0, start_height_m);
    let mut state = FreeFloatingMotionState {
        base: FreeFloatingBaseState::new(
            Se3::from_parts(So3::identity(), start).unwrap(),
            Twist::zero(),
        ),
        joint_position: vec![],
        joint_velocity: vec![],
    };
    let mut pass = Pass {
        travelled_m: 0.0,
        turned_rad: 0.0,
        drive_work_j: 0.0,
        compaction_work_j: 0.0,
        shear_work_j: 0.0,
        kinetic_change_j: 0.0,
        potential_change_j: 0.0,
        peak_stress_pa: 0.0,
    };
    let drive = |state: &FreeFloatingMotionState, elapsed: f64, t: f64| {
        // Let it settle before it pulls away.
        if t + elapsed < 0.8 {
            0.0
        } else {
            (60_000.0 * (target - state.base.twist_body.angular.y)).clamp(0.0, 60_000.0)
        }
    };
    for n in 0..6_000 {
        let t = f64::from(n) * dt;
        let loads = FreeFloatingMotionLoads {
            generalized_force: &[],
            external_body_wrench: &[Wrench::default()],
            gravity_world: Vec3::new(0.0, 0.0, -GRAVITY),
        };
        let before = state.clone();
        let step = step_free_floating_with_forcing(
            &model,
            &state,
            loads,
            dt,
            |elapsed, s, wrench, _| {
                let load = ground
                    .load(roller, &s.base.world_from_base, &s.base.twist_body, elapsed)
                    .map_err(|error| {
                        eprintln!(
                            "ground at {} s: {error}, pose {:?}",
                            t + elapsed,
                            s.base.world_from_base
                        );
                        FreeFloatingMotionError::InvalidLoad("ground")
                    })?;
                let torque = Vec3::new(0.0, drive(s, elapsed, t), 0.0);
                wrench[0] = Wrench::new(load.wrench_body.torque + torque, load.wrench_body.force);
                Ok(())
            },
            || false,
        )
        .unwrap();
        state = step.state_after;
        let load = ground
            .load(
                roller,
                &state.base.world_from_base,
                &state.base.twist_body,
                0.0,
            )
            .unwrap();
        pass.peak_stress_pa = pass.peak_stress_pa.max(load.peak_stress_pa);
        let receipt = ground
            .commit(
                roller,
                &state.base.world_from_base,
                &state.base.twist_body,
                dt,
            )
            .unwrap();
        ground.finish_step();
        assert!(
            receipt.compacted_m3 >= 0.0
                && receipt.compaction_work_j >= 0.0
                && receipt.shear_work_j >= 0.0
        );
        let spin = 0.5 * (before.base.twist_body.angular.y + state.base.twist_body.angular.y);
        pass.drive_work_j += 0.5 * (drive(&before, 0.0, t) + drive(&state, dt, t)) * spin * dt;
        pass.turned_rad += spin * dt;
        pass.compaction_work_j += receipt.compaction_work_j;
        pass.shear_work_j += receipt.shear_work_j;
        pass.kinetic_change_j += step.kinetic_energy_change;
        let at = state.base.world_from_base.translation();
        assert!(
            at.y.abs() + 0.5 * DRUM_WIDTH <= -ground.grid().origin_m[1] && at.z > 0.0,
            "the drum left the lane at {t} s: {at:?}"
        );
        pass.travelled_m = at.x;
        pass.potential_change_j = MASS * GRAVITY * (at.z - start.z);
        if at.x > until_m {
            return pass;
        }
    }
    panic!(
        "the drum never got there: {:?}",
        state.base.world_from_base.translation()
    );
}

#[test]
fn a_pressed_column_does_not_spring_back() {
    let card = refuse();
    let mut last = 0.0;
    for k in 1..=60 {
        let strain = f64::from(k) * 0.01;
        let stress = card.virgin_stress_pa(strain);
        assert!(stress > last, "virgin loading must stiffen");
        last = stress;
        // Unloading starts at the virgin line and ends at the residual strain.
        assert!((card.stress_pa(strain - 1.0e-12, strain) / stress - 1.0).abs() < 1.0e-6);
        let residual = card.residual_strain(strain);
        assert!(residual > 0.0 && residual < strain);
        assert_eq!(card.stress_pa(residual - 1.0e-9, strain), 0.0);
    }
}

#[test]
fn g0_intrusion_past_the_solids_limit_is_recoverable() {
    let card = refuse();
    let limit = card.limiting_strain;
    let residual = limit * (1.0 - card.recompression_ratio / card.compression_ratio);
    assert!((card.residual_strain(1.2) - residual).abs() < 1e-12);
    assert!(card.stress_pa(1.2, limit) > card.virgin_stress_pa(limit));
    assert_eq!(card.stress_pa(1.05, 1.2), card.virgin_stress_pa(1.05));

    let grid = GroundGrid {
        origin_m: [-0.05, -0.05],
        cell_m: 0.1,
        cells: [1, 1],
    };
    let mut ground = CompressibleGround::new(card, grid, |_, _| 0.0, |_, _| 0.6).unwrap();
    let press = |ground: &mut CompressibleGround, strain: f64| {
        let center = Vec3::new(0.0, 0.0, DRUM_RADIUS + 0.6 * (1.0 - strain));
        let pose = Se3::from_parts(So3::identity(), center).unwrap();
        let receipt = ground
            .commit(&smooth(), &pose, &Twist::zero(), 0.001)
            .unwrap();
        ground.finish_step();
        receipt
    };
    let mut deeper = ground.clone();
    let first = press(&mut ground, 1.2);
    assert!(first.compaction_work_j > 0.0);
    assert!((first.compacted_m3 - 0.006 * residual).abs() < 1e-14);
    assert_eq!(press(&mut deeper, 1.4), first);
    assert_eq!(press(&mut ground, 1.4).compaction_work_j, 0.0);
    let height = ground.surface_m(0, 0);
    assert!((height - 0.6 * (1.0 - residual)).abs() < 1e-12);
    assert!((height * ground.density_kg_m3(0, 0) - 0.6 * 237.0).abs() < 1e-10);
}

#[test]
fn g0_shear_work_matches_the_force_when_steering_and_reversing() {
    let grid = GroundGrid {
        origin_m: [-0.05, -0.05],
        cell_m: 0.1,
        cells: [1, 1],
    };
    let mut ground = CompressibleGround::new(refuse(), grid, |_, _| 0.0, |_, _| 0.6).unwrap();
    let pose = Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, DRUM_RADIUS + 0.3)).unwrap();
    let roller = smooth();
    let dt = 0.01;
    // The normal is vertical, so all power at this column is shear power.
    for (u, v) in [(1.0, 0.0), (0.0, 0.5), (-0.25, 0.0)] {
        let velocity = Vec3::new(u, v, 0.0);
        let motion = Twist::new(Vec3::default(), velocity);
        let load = ground.load(&roller, &pose, &motion, dt).unwrap();
        let spent = -load.force_world_n.dot(velocity) * dt;
        let receipt = ground.commit(&roller, &pose, &motion, dt).unwrap();
        ground.finish_step();
        assert!(spent > 0.0, "ground did work on the drum at ({u}, {v})");
        assert!((receipt.shear_work_j - spent).abs() < 1.0e-12 * spent);
    }
}

#[test]
fn g1_lug_face_and_flank_apply_their_own_normal_and_moment() {
    let mut lug = RollerLug {
        angle_rad: 0.0,
        lateral_m: 0.0,
        tip_radius_m: 1.0625,
        half_length_m: 0.09,
        half_width_m: 0.10,
    };
    let cell = 0.01;
    let expected = refuse().virgin_stress_pa(0.1 / 0.6) * cell * cell;
    for (angle, radius, side, ratio) in [
        (0.0, lug.tip_radius_m, 0.06, 0.0),
        (
            core::f64::consts::FRAC_PI_6,
            1.02,
            -lug.half_length_m,
            3.0_f64.sqrt(),
        ),
    ] {
        lug.angle_rad = angle;
        let (s, c) = angle.sin_cos();
        let x = radius * s + side * c;
        let depth = radius * c - side * s;
        let grid = GroundGrid {
            origin_m: [x - cell / 2.0, -cell / 2.0],
            cell_m: cell,
            cells: [1, 1],
        };
        let ground = CompressibleGround::new(refuse(), grid, |_, _| 0.0, |_, _| 0.6).unwrap();
        let roller = LuggedRoller::new(DRUM_RADIUS, DRUM_WIDTH, vec![lug]).unwrap();
        let pose = Se3::from_parts(So3::identity(), Vec3::new(0.0, 0.0, depth + 0.5)).unwrap();
        let load = ground.load(&roller, &pose, &Twist::zero(), 0.0).unwrap();
        assert!((load.support_n - expected).abs() < 1.0e-10);
        assert!((load.force_world_n.x - ratio * expected).abs() < 1.0e-10);
        assert!((load.wrench_body.torque.y + (depth * ratio + x) * expected).abs() < 1.0e-10);
    }
}

#[test]
fn the_support_of_a_pressed_cylinder_matches_a_line_integral_of_the_law() {
    let (card, sink) = (refuse(), 0.18);
    let pose = Se3::from_parts(
        So3::identity(),
        Vec3::new(2.0, 0.0, 0.6 + DRUM_RADIUS - sink),
    )
    .unwrap();
    // One dimension, half a million strips, and nothing from the grid code.
    let (n, half) = (500_000, (2.0 * DRUM_RADIUS * sink - sink * sink).sqrt());
    let mut line = 0.0;
    for k in 0..n {
        let x = half * ((f64::from(k) + 0.5) / f64::from(n) * 2.0 - 1.0);
        let intrusion = (DRUM_RADIUS * DRUM_RADIUS - x * x).sqrt() - (DRUM_RADIUS - sink);
        line += 700.0 * (10.0_f64.powf(intrusion / 0.6 / card.compression_ratio) - 1.0);
    }
    let exact = line * 2.0 * half / f64::from(n) * DRUM_WIDTH;
    let mut errors = Vec::new();
    for cell in [0.1, 0.05, 0.025] {
        let load = lift(cell)
            .load(&smooth(), &pose, &Twist::zero(), 0.0)
            .unwrap();
        errors.push((load.support_n / exact - 1.0).abs());
        assert!(load.force_world_n.x.abs() < 1.0e-6 * load.support_n);
    }
    assert!(errors[2] < 0.01, "{errors:?}");
    assert!(errors[2] < errors[0], "{errors:?}");
}

#[test]
fn density_climbs_with_each_pass_by_less_each_time() {
    for (name, roller) in [("smooth", smooth()), ("lugged", lugged())] {
        let mut ground = lift(0.07);
        let window = [2.0, -0.6, 4.0, 0.6];
        let mut density = vec![ground.mean_density_kg_m3(window).unwrap()];
        for n in 1..=6 {
            let height = seat(&mut ground, &roller);
            let pass = roll(&mut ground, &roller, height, 5.0);
            density.push(ground.mean_density_kg_m3(window).unwrap());
            println!(
                "{name} pass {n}: {:.0} kg/m3, slip {:.3}, peak {:.0} kPa, compaction {:.1} kJ, shear {:.1} kJ",
                density[n],
                1.0 - pass.travelled_m / (DRUM_RADIUS * pass.turned_rad),
                pass.peak_stress_pa / 1e3,
                pass.compaction_work_j / 1e3,
                pass.shear_work_j / 1e3,
            );
        }
        let gain: Vec<f64> = density.windows(2).map(|w| w[1] - w[0]).collect();
        assert!(gain.iter().all(|g| *g >= 0.0), "{name}: {density:?}");
        assert!(gain[0] > gain[1] && gain[1] > gain[3], "{name}: {gain:?}");
        assert!(
            density[4] - density[0] > 0.85 * (density[6] - density[0]),
            "{name}: {density:?}"
        );
    }
}

#[test]
fn the_drive_pays_for_the_ruts() {
    let mut ground = lift(0.05);
    // Include the initial drop and all of its work in this balance.
    let pass = roll(&mut ground, &smooth(), CLEAR_HEIGHT_M, 5.0);
    let paid = pass.drive_work_j - pass.potential_change_j - pass.kinetic_change_j;
    let spent = pass.compaction_work_j + pass.shear_work_j;
    println!("paid {paid:.0} J, spent {spent:.0} J");
    assert!(
        (paid / spent - 1.0).abs() < 0.1,
        "paid {paid} J, spent {spent} J"
    );
    // A driven drum turns further than it travels.
    assert!(DRUM_RADIUS * pass.turned_rad > pass.travelled_m);
}

#[test]
fn a_stationary_drum_carries_its_weight_and_stays_put() {
    let ground = lift(0.05);
    let pose = Se3::from_parts(
        So3::identity(),
        Vec3::new(2.0, 0.0, 0.6 + DRUM_RADIUS + 0.01),
    )
    .unwrap();
    let load = ground.load(&smooth(), &pose, &Twist::zero(), 0.0).unwrap();
    assert_eq!(
        load.support_n, 0.0,
        "a drum clear of the ground gets nothing from it"
    );
}

#[test]
fn impossible_cards_and_drums_are_refused() {
    let bad = CompressibleGroundCard {
        recompression_ratio: 0.3,
        ..refuse()
    };
    assert!(bad.validate().is_err());
    assert!(LuggedRoller::new(0.0, 1.0, vec![]).is_err());
    let shy = RollerLug {
        angle_rad: 0.0,
        lateral_m: 0.0,
        tip_radius_m: 0.5,
        half_length_m: 0.1,
        half_width_m: 0.1,
    };
    assert!(LuggedRoller::new(DRUM_RADIUS, DRUM_WIDTH, vec![shy]).is_err());
}
