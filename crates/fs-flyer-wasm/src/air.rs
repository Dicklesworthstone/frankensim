//! The air around the flying aircraft, for the page to draw and to probe.
//!
//! [`FlyerFlightSystem::air_into`](crate::system::FlyerFlightSystem::air_into)
//! writes what one accepted step left behind: the pose, the wind, the
//! propellers' induction, the circulation of every strip and the force on it.
//! [`FlyerAir`] turns those words into the velocity of the air at any point. It
//! flies nothing, so it can live in another worker, and it can draw a recorded
//! step.
//!
//! The velocity is the sum the loads are computed in: the wind, which is the
//! same everywhere at one moment; the lattice's bound and trailing vortices
//! with their images in the ground ([`fs_wing::component::LatticeAir`]); and
//! the two propellers' straight streams (`DiskAxes::wash_factors`). The wake is
//! prescribed: straight legs trailing aft of the wings. A stream ends two
//! radii from its disk and does not narrow, so it alone does not keep the
//! air's volume. There is no pressure, turbulence or boundary layer here.

use fs_airscrew::wing_coupling::spatial::DiskAxes;
use fs_wing::component::{AirAtPose, LatticeAir, quat_rotate_b2w, quat_rotate_w2b};

use crate::system::{
    FlyerDynamicCard, FlyerSystemError, GRAVITY_MPS2, SlipstreamCoupling,
    build_flyer_lifting_surface_for_coupling, design_of, v3_add, v3_cross, v3_dot, v3_norm,
    v3_scale, v3_sub,
};

/// Words of an air record before the strips' own. In order: time [s]; position of the centre of gravity [m];
/// orientation `[w, x, y, z]`; velocity [m/s]; body angular velocity [rad/s]; wind [m/s]; induction of the left
/// and the right propeller [m/s]; their thrust [N]; force on the airframe without its weight [N]; moment on it, in
/// body axes [N m]; force of the rail and the sand on it [N]; drag of the struts, wires and pilot [N]. Then one
/// circulation a strip [m^2/s], and the force on each strip in body axes [N]. World axes are north-east-down.
pub const AIR_HEAD: usize = 31;

/// Inside this distance of a vortex line a traced path is drawn with a weaker swirl [m]; see
/// [`AirAtPose::velocity_world`]. The probe and the forces do not use it.
pub const TRACE_CORE_M: f64 = 0.1;

/// The slowest flow a streamline is followed in [m/s].
const STILL_MPS: f64 = 0.2;

/// The longest time between two records that smoke is carried over [s]. A replay that jumps has more.
const MAX_CARRY_S: f64 = 0.25;

/// The longest step smoke is carried in [s].
const CARRY_STEP_S: f64 = 1.0 / 60.0;

/// What moves the air at one point, in world axes [m/s].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AirVelocity {
    /// The wind over the ground, gusts included.
    pub wind: [f64; 3],
    /// The vortices of the wings, canard and rudders, and their images in the ground.
    pub wings: [f64; 3],
    /// The propellers' streams.
    pub propellers: [f64; 3],
}

impl AirVelocity {
    /// The velocity of the air over the ground.
    #[must_use]
    pub fn total(self) -> [f64; 3] {
        v3_add(self.wind, v3_add(self.wings, self.propellers))
    }
}

/// Whose eyes see the air move, in the numbering of `FlyerAirView::velocities`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seen {
    /// Someone standing on the sand.
    FromTheGround,
    /// Someone on board, for whom the aircraft stands still.
    FromAboard,
    /// Nobody: what the wings and the propellers add to the wind.
    Added,
}

/// What a force arrow stands for, in the numbering of [`FlyerAir::forces`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Arrow {
    /// The part of a strip's force across the wind it flies in.
    Lift = 0,
    /// The part along it.
    Drag = 1,
    /// One propeller's thrust.
    Thrust = 2,
    /// The aircraft's weight.
    Weight = 3,
    /// The rail and the sand.
    Ground = 4,
    /// Struts, wires and pilot.
    Struts = 5,
    /// Everything together, weight included.
    Net = 6,
    /// The moment about the centre of gravity [N m].
    Moment = 7,
}

/// One accepted step, read from its words.
#[derive(Clone, Debug)]
struct Instant {
    time_s: f64,
    position: [f64; 3],
    orientation: [f64; 4],
    velocity: [f64; 3],
    omega_body: [f64; 3],
    wind: [f64; 3],
    induction: [f64; 2],
    thrust: [f64; 2],
    force: [f64; 3],
    torque_body: [f64; 3],
    ground: [f64; 3],
    struts_n: f64,
    gamma: Vec<f64>,
    strip_force_body: Vec<[f64; 3]>,
    vortices: AirAtPose,
}

/// The Flyer's vortices and propeller streams, and the last two records it was shown.
#[derive(Clone, Debug)]
pub struct FlyerAir {
    lattice: LatticeAir,
    /// The middle of each strip's bound vortices, from the centre of gravity [m].
    strip_arms_m: Vec<[f64; 3]>,
    axes: DiskAxes,
    disks_m: [[f64; 3]; 2],
    disk_radius_m: f64,
    cg_m: [f64; 3],
    struts_arm_m: [f64; 3],
    skid_drop_m: f64,
    weight_n: f64,
    rho_kg_m3: f64,
    wing_strips: usize,
    now: Option<Instant>,
    before: Option<Instant>,
}

impl FlyerAir {
    /// The air around the aircraft `card` describes.
    ///
    /// # Errors
    /// Whatever building its lifting surfaces refuses.
    pub fn new(card: &FlyerDynamicCard) -> Result<Self, FlyerSystemError> {
        let design = design_of(card);
        let (surfaces, ..) = build_flyer_lifting_surface_for_coupling(
            card,
            &design,
            SlipstreamCoupling::Reciprocal,
        )?;
        let lattice = surfaces.air().map_err(refused)?;
        let mut strip_arms_m = vec![[0.0; 3]; surfaces.strip_count()];
        for v in lattice.vortices() {
            let middle = v3_scale(v3_add(v.a, v.b), 0.5);
            let arm = v3_scale(v3_sub(middle, design.cg_m), v.share);
            strip_arms_m[v.strip] = v3_add(strip_arms_m[v.strip], arm);
        }
        Ok(Self {
            lattice,
            strip_arms_m,
            axes: DiskAxes::new([[1.0, 0.0, 0.0]; 2])
                .map_err(|e| FlyerSystemError::AeroRefusal(e.message))?,
            disks_m: [design.disks[0].center_m, design.disks[1].center_m],
            disk_radius_m: design.rotor.radius_m,
            cg_m: design.cg_m,
            struts_arm_m: [0.0, 0.0, design.drag_z_m - design.cg_m[2]],
            skid_drop_m: card.skid_drop_m,
            weight_n: card.mass_kg * GRAVITY_MPS2,
            rho_kg_m3: card.air_state()?.density,
            wing_strips: 2 * design.n_span_wing,
            now: None,
            before: None,
        })
    }

    /// Words of one record: [`AIR_HEAD`], then four for each strip.
    #[must_use]
    pub fn record_len(&self) -> usize {
        AIR_HEAD + 4 * self.strip_arms_m.len()
    }

    /// Show the next record. The one before it is kept to carry smoke between the two.
    ///
    /// # Errors
    /// [`FlyerSystemError`] for a record of another length, a word that is not finite, or a pose that is no pose.
    pub fn show(&mut self, words: &[f64]) -> Result<(), FlyerSystemError> {
        if words.len() != self.record_len() {
            return Err(FlyerSystemError::InvalidSnapshotBuffer {
                expected: self.record_len(),
                got: words.len(),
            });
        }
        if !words.iter().all(|w| w.is_finite()) {
            return Err(FlyerSystemError::NonFiniteInput);
        }
        let v3 = |at: usize| [words[at], words[at + 1], words[at + 2]];
        let strips = self.strip_arms_m.len();
        let gamma = words[AIR_HEAD..AIR_HEAD + strips].to_vec();
        let position = v3(1);
        let orientation = [words[4], words[5], words[6], words[7]];
        let vortices = self
            .lattice
            .at(position, orientation, &gamma)
            .map_err(refused)?;
        let next = Instant {
            time_s: words[0],
            position,
            orientation,
            velocity: v3(8),
            omega_body: v3(11),
            wind: v3(14),
            induction: [words[17], words[18]],
            thrust: [words[19], words[20]],
            force: v3(21),
            torque_body: v3(24),
            ground: v3(27),
            struts_n: words[30],
            gamma,
            strip_force_body: words[AIR_HEAD + strips..]
                .chunks_exact(3)
                .map(|f| [f[0], f[1], f[2]])
                .collect(),
            vortices,
        };
        self.before = self.now.replace(next);
        Ok(())
    }

    /// A place given from the centre of gravity in body axes [m], in the world.
    ///
    /// # Errors
    /// [`FlyerSystemError::AeroRefusal`] before the first record.
    pub fn to_world(&self, arm_body: [f64; 3]) -> Result<[f64; 3], FlyerSystemError> {
        Ok(self.shown()?.place(arm_body))
    }

    /// The air's velocity at a world point.
    ///
    /// # Errors
    /// [`FlyerSystemError`] before the first record, or for a point that is not finite.
    pub fn velocity(&self, point: [f64; 3]) -> Result<AirVelocity, FlyerSystemError> {
        self.flow(self.shown()?, point, 0.0)
    }

    /// The air's velocity at a world point as `seen`.
    ///
    /// # Errors
    /// As [`Self::velocity`].
    pub fn seen(&self, point: [f64; 3], seen: Seen) -> Result<[f64; 3], FlyerSystemError> {
        let v = self.velocity(point)?;
        Ok(match seen {
            Seen::FromTheGround => v.total(),
            Seen::FromAboard => v3_sub(v.total(), self.shown()?.moving_with(point)),
            Seen::Added => v3_add(v.wings, v.propellers),
        })
    }

    /// Kutta and Joukowski's check on the picture, for the two wings [N]: what the drawn bound vortices carry in
    /// the drawn air, density times circulation times the wind they meet, and the solver's own force along the
    /// same directions. They agree while the flow is attached. A strip's profile drag lies along the wind it
    /// meets, so neither number holds it.
    ///
    /// # Errors
    /// [`FlyerSystemError::AeroRefusal`] before the first record.
    pub fn wing_check(&self) -> Result<[f64; 2], FlyerSystemError> {
        let m = self.shown()?;
        let mut drawn = vec![[0.0; 3]; self.wing_strips];
        for (v, &(a, b, circulation)) in self.lattice.vortices().iter().zip(m.vortices.bound()) {
            if let Some(sum) = drawn.get_mut(v.strip) {
                let (a, b) = (m.vortices.to_world(a), m.vortices.to_world(b));
                let past = self.seen(v3_scale(v3_add(a, b), 0.5), Seen::FromAboard)?;
                let lift = v3_cross(past, v3_sub(b, a));
                *sum = v3_add(*sum, v3_scale(lift, self.rho_kg_m3 * circulation));
            }
        }
        let mut sums = [0.0; 2];
        for (drawn, &solved) in drawn.iter().zip(&m.strip_force_body) {
            let size = v3_norm(*drawn);
            if size > 0.0 {
                let solved = quat_rotate_b2w(m.orientation, solved);
                sums[0] += size;
                sums[1] += v3_dot(solved, *drawn) / size;
            }
        }
        Ok(sums)
    }

    /// How fast the vortices' flow spreads apart at a world point [1/s]: zero, but for round-off, away from
    /// their lines. The propellers' streams are left out: they do not keep the air's volume.
    ///
    /// # Errors
    /// As [`Self::velocity`].
    pub fn spreading(&self, point: [f64; 3]) -> Result<f64, FlyerSystemError> {
        const H: f64 = 1.0e-3;
        let mut sum = 0.0;
        for i in 0..3 {
            let (mut ahead, mut behind) = (point, point);
            ahead[i] += H;
            behind[i] -= H;
            sum += self.velocity(ahead)?.wings[i] - self.velocity(behind)?.wings[i];
        }
        Ok(sum / (2.0 * H))
    }

    /// The path the air takes past the aircraft from `seed`, as someone on board sees it at this moment:
    /// `count` steps of `step_m` metres, drawn in the world. A path that meets the ground or still air stays
    /// where it stopped.
    ///
    /// # Errors
    /// As [`Self::velocity`].
    pub fn streamline(
        &self,
        seed: [f64; 3],
        step_m: f64,
        count: usize,
        out: &mut Vec<[f64; 3]>,
    ) -> Result<(), FlyerSystemError> {
        let m = self.shown()?;
        let along = |p: [f64; 3]| -> Result<Option<[f64; 3]>, FlyerSystemError> {
            let past = v3_sub(self.flow(m, p, TRACE_CORE_M)?.total(), m.moving_with(p));
            let speed = v3_norm(past);
            Ok((speed > STILL_MPS).then(|| v3_scale(past, 1.0 / speed)))
        };
        let mut p = seed;
        out.push(p);
        for _ in 0..count {
            let next = runge_kutta(p, step_m, along)?;
            // World axes point down: above the ground is negative.
            if let Some(next) = next.filter(|n| n[2] < 0.0) {
                p = next;
            }
            out.push(p);
        }
        Ok(())
    }

    /// Carry smoke with the air from the record before to this one. False, and nothing moved, when there is no
    /// record before or the two do not follow each other.
    ///
    /// Over the step the aircraft moves about as far as the air past it changes, so the paths are traced in the
    /// aircraft's own frame, in the flow of the middle of the step.
    ///
    /// # Errors
    /// As [`Self::velocity`].
    pub fn carry(&self, points: &mut [[f64; 3]]) -> Result<bool, FlyerSystemError> {
        let now = self.shown()?;
        let Some(before) = &self.before else {
            return Ok(false);
        };
        let dt = now.time_s - before.time_s;
        if !(dt > 0.0 && dt <= MAX_CARRY_S) {
            return Ok(false);
        }
        let middle = self.between(before, now)?;
        let steps = (dt / CARRY_STEP_S).ceil().max(1.0);
        let h = dt / steps;
        let past = |arm: [f64; 3]| -> Result<Option<[f64; 3]>, FlyerSystemError> {
            let p = middle.place(arm);
            let v = v3_sub(
                self.flow(&middle, p, TRACE_CORE_M)?.total(),
                middle.moving_with(p),
            );
            Ok(Some(quat_rotate_w2b(middle.orientation, v)))
        };
        for point in points {
            let mut arm = quat_rotate_w2b(before.orientation, v3_sub(*point, before.position));
            for _ in 0..steps as usize {
                if let Some(next) = runge_kutta(arm, h, past)? {
                    arm = next;
                }
            }
            *point = now.place(arm);
            // The ground stops it.
            point[2] = point[2].min(0.0);
        }
        Ok(true)
    }

    /// The vortex lines as the solver has them, each `(trailing, from, to, circulation)` in the world: bound
    /// segments, and `leg_m` metres of the legs aft of them. The circulation is right-handed from the first end
    /// to the second [m^2/s]. Legs that start at one point are one line. A leg is drawn down to the ground only.
    ///
    /// # Errors
    /// [`FlyerSystemError::AeroRefusal`] before the first record.
    pub fn vortex_lines(
        &self,
        leg_m: f64,
    ) -> Result<Vec<(bool, [f64; 3], [f64; 3], f64)>, FlyerSystemError> {
        let m = self.shown()?;
        let mut lines = Vec::new();
        let mut legs: Vec<([f64; 3], f64)> = Vec::new();
        for &(a, b, circulation) in m.vortices.bound() {
            lines.push((
                false,
                m.vortices.to_world(a),
                m.vortices.to_world(b),
                circulation,
            ));
            for (start, strength) in [(a, -circulation), (b, circulation)] {
                match legs
                    .iter_mut()
                    .find(|(at, _)| v3_norm(v3_sub(*at, start)) < 1.0e-6)
                {
                    Some((_, sum)) => *sum += strength,
                    None => legs.push((start, strength)),
                }
            }
        }
        let aft = quat_rotate_b2w(m.orientation, self.lattice.wake_aft_body());
        for (start, strength) in legs {
            let from = m.vortices.to_world(start);
            let mut length = leg_m;
            if aft[2] > 0.0 {
                length = length.min((-from[2] / aft[2]).max(0.0));
            }
            lines.push((true, from, v3_add(from, v3_scale(aft, length)), strength));
        }
        Ok(lines)
    }

    /// The forces of the step as `(what, where, vector)` in the world [m, N; N m for the moment].
    ///
    /// # Errors
    /// [`FlyerSystemError::AeroRefusal`] before the first record.
    pub fn forces(&self) -> Result<Vec<(Arrow, [f64; 3], [f64; 3])>, FlyerSystemError> {
        let m = self.shown()?;
        let to_world = |v: [f64; 3]| quat_rotate_b2w(m.orientation, v);
        // The way the air meets a place on the aircraft, before the wings bend it.
        let meets = |p: [f64; 3]| {
            let past = v3_sub(m.wind, m.moving_with(p));
            let speed = v3_norm(past);
            if speed > 0.0 {
                v3_scale(past, 1.0 / speed)
            } else {
                [0.0; 3]
            }
        };
        let mut arrows = Vec::with_capacity(2 * self.strip_arms_m.len() + 7);
        for (&arm, &force) in self.strip_arms_m.iter().zip(&m.strip_force_body) {
            let at = m.place(arm);
            let force = to_world(force);
            let stream = meets(at);
            let drag = v3_scale(stream, v3_dot(force, stream));
            arrows.push((Arrow::Lift, at, v3_sub(force, drag)));
            arrows.push((Arrow::Drag, at, drag));
        }
        for (disk, thrust) in self.disks_m.iter().zip(m.thrust) {
            let at = m.place(v3_sub(*disk, self.cg_m));
            arrows.push((Arrow::Thrust, at, to_world([thrust, 0.0, 0.0])));
        }
        let struts = m.place(self.struts_arm_m);
        arrows.push((Arrow::Struts, struts, v3_scale(meets(struts), m.struts_n)));
        let weight = [0.0, 0.0, self.weight_n];
        arrows.push((Arrow::Weight, m.position, weight));
        let skids = m.place([0.0, 0.0, self.skid_drop_m]);
        arrows.push((Arrow::Ground, skids, m.ground));
        arrows.push((Arrow::Net, m.position, v3_add(m.force, weight)));
        arrows.push((Arrow::Moment, m.position, to_world(m.torque_body)));
        Ok(arrows)
    }

    fn shown(&self) -> Result<&Instant, FlyerSystemError> {
        self.now
            .as_ref()
            .ok_or_else(|| FlyerSystemError::AeroRefusal("no step has been shown yet".into()))
    }

    fn flow(&self, m: &Instant, p: [f64; 3], core_m: f64) -> Result<AirVelocity, FlyerSystemError> {
        // Farther out than any page draws; it keeps the geometry finite.
        if !p.iter().all(|x| x.abs() <= 1.0e6) {
            return Err(FlyerSystemError::NonFiniteInput);
        }
        let wash = self
            .axes
            .wash_factors(m.vortices.to_panels(p), self.disks_m, self.disk_radius_m)
            .map_err(|e| FlyerSystemError::AeroRefusal(e.message))?;
        let aft = -(wash[0] * m.induction[0] + wash[1] * m.induction[1]);
        Ok(AirVelocity {
            wind: m.wind,
            wings: m.vortices.velocity_world(p, core_m),
            propellers: quat_rotate_b2w(m.orientation, [aft, 0.0, 0.0]),
        })
    }

    /// The middle of the step between two records.
    fn between(&self, a: &Instant, b: &Instant) -> Result<Instant, FlyerSystemError> {
        let half = |x: [f64; 3], y: [f64; 3]| v3_scale(v3_add(x, y), 0.5);
        // The same turn has two quaternions: add the nearer one.
        let sign = if (0..4)
            .map(|i| a.orientation[i] * b.orientation[i])
            .sum::<f64>()
            < 0.0
        {
            -1.0
        } else {
            1.0
        };
        let sum: [f64; 4] = core::array::from_fn(|i| a.orientation[i] + sign * b.orientation[i]);
        let size = sum.iter().map(|x| x * x).sum::<f64>().sqrt();
        let orientation = sum.map(|x| x / size);
        let position = half(a.position, b.position);
        let gamma: Vec<f64> = a
            .gamma
            .iter()
            .zip(&b.gamma)
            .map(|(x, y)| 0.5 * (x + y))
            .collect();
        Ok(Instant {
            time_s: 0.5 * (a.time_s + b.time_s),
            position,
            orientation,
            // What the step moved it by, so that still air stays where it is.
            velocity: v3_scale(v3_sub(b.position, a.position), 1.0 / (b.time_s - a.time_s)),
            omega_body: half(a.omega_body, b.omega_body),
            wind: half(a.wind, b.wind),
            induction: core::array::from_fn(|i| 0.5 * (a.induction[i] + b.induction[i])),
            vortices: self
                .lattice
                .at(position, orientation, &gamma)
                .map_err(refused)?,
            gamma,
            ..b.clone()
        })
    }
}

impl Instant {
    /// A point given from the centre of gravity in body axes, in the world.
    fn place(&self, arm_body: [f64; 3]) -> [f64; 3] {
        v3_add(self.position, quat_rotate_b2w(self.orientation, arm_body))
    }

    /// The velocity a world point has when it moves with the aircraft.
    fn moving_with(&self, p: [f64; 3]) -> [f64; 3] {
        let turn = quat_rotate_b2w(self.orientation, self.omega_body);
        v3_add(self.velocity, v3_cross(turn, v3_sub(p, self.position)))
    }
}

fn refused(e: fs_wing::component::LiftingSurfaceError) -> FlyerSystemError {
    FlyerSystemError::AeroRefusal(e.to_string())
}

/// One classical fourth-order step; `None` where the flow gives no direction.
fn runge_kutta(
    p: [f64; 3],
    h: f64,
    slope: impl Fn([f64; 3]) -> Result<Option<[f64; 3]>, FlyerSystemError>,
) -> Result<Option<[f64; 3]>, FlyerSystemError> {
    let Some(k1) = slope(p)? else { return Ok(None) };
    let Some(k2) = slope(v3_add(p, v3_scale(k1, 0.5 * h)))? else {
        return Ok(None);
    };
    let Some(k3) = slope(v3_add(p, v3_scale(k2, 0.5 * h)))? else {
        return Ok(None);
    };
    let Some(k4) = slope(v3_add(p, v3_scale(k3, h)))? else {
        return Ok(None);
    };
    let sum = v3_add(v3_add(k1, k4), v3_scale(v3_add(k2, k3), 2.0));
    Ok(Some(v3_add(p, v3_scale(sum, h / 6.0))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::system::{FlyerFlightSystem, PitchDamper};

    /// The aircraft after `steps` steps of 1/120 s with the damper on, and its air at the last two of them.
    fn flown(
        card: FlyerDynamicCard,
        headwind: f64,
        in_air: bool,
        steps: u32,
    ) -> (FlyerFlightSystem, FlyerAir) {
        let mut air = FlyerAir::new(&card).unwrap();
        let mut flyer =
            FlyerFlightSystem::launched(card, headwind, in_air, SlipstreamCoupling::Reciprocal)
                .unwrap();
        flyer.set_assist(Some(PitchDamper::emergence_test(flyer.card())));
        let mut words = vec![0.0; air.record_len()];
        for step in 0..steps {
            flyer.step(1.0 / 120.0).unwrap();
            if step + 2 >= steps {
                flyer.air_into(&mut words).unwrap();
                air.show(&words).unwrap();
            }
        }
        (flyer, air)
    }

    fn cruising() -> (FlyerFlightSystem, FlyerAir) {
        flown(FlyerDynamicCard::airborne_trim_cruise(true), 5.0, true, 60)
    }

    /// Density times the drawn circulation of each bound segment, crossed with the air that meets it, is the
    /// force the solver put on that wing, its profile drag left out. The flight speed alone is not enough:
    /// each wing flies in the other's wash.
    #[test]
    fn the_drawn_vortices_carry_the_wings() {
        let (flyer, air) = cruising();
        let m = air.shown().unwrap();
        let rho = flyer.card().rho_kg_m3;
        for (name, strips) in [("lower wing", 0..8), ("upper wing", 8..16)] {
            let mut solver = [0.0; 3];
            for s in strips.clone() {
                let at = m.place(air.strip_arms_m[s]);
                // The strip's own profile drag, 0.015 of the dynamic pressure on its area.
                let past = v3_sub(m.moving_with(at), m.wind);
                let area = 12.29 / 8.0 * 1.981;
                let profile = v3_scale(past, -0.5 * rho * area * 0.015 * v3_norm(past));
                let force = quat_rotate_b2w(m.orientation, m.strip_force_body[s]);
                solver = v3_add(solver, v3_sub(force, profile));
            }
            let from_air = |bent: bool| {
                let mut sum = [0.0; 3];
                for (v, &(a, b, circulation)) in
                    air.lattice.vortices().iter().zip(m.vortices.bound())
                {
                    if strips.contains(&v.strip) {
                        let (a, b) = (m.vortices.to_world(a), m.vortices.to_world(b));
                        let middle = v3_scale(v3_add(a, b), 0.5);
                        let met = if bent {
                            air.velocity(middle).unwrap().total()
                        } else {
                            m.wind
                        };
                        let past = v3_sub(met, m.moving_with(middle));
                        sum = v3_add(
                            sum,
                            v3_scale(v3_cross(past, v3_sub(b, a)), rho * circulation),
                        );
                    }
                }
                sum
            };
            let apart = |f: [f64; 3]| v3_norm(v3_sub(f, solver)) / v3_norm(solver);
            println!(
                "{name}: solver {solver:?} N; from the air {:?} N, {:.3} % apart; from the flight speed {:.3} % apart",
                from_air(true),
                100.0 * apart(from_air(true)),
                100.0 * apart(from_air(false)),
            );
            assert!(solver[2] < -1000.0, "the {name} lifts: {solver:?} N");
            assert!(
                apart(from_air(true)) < 0.02,
                "{name}: {} apart",
                apart(from_air(true))
            );
            assert!(
                apart(from_air(false)) > 0.02,
                "{name}: {} apart",
                apart(from_air(false))
            );
        }
        // The page's own check says the same.
        let [drawn, solved] = air.wing_check().unwrap();
        println!("the drawn vortices carry {drawn:.1} N of {solved:.1} N");
        assert!(
            drawn > 2000.0 && (drawn - solved).abs() < 0.02 * solved,
            "{drawn} N of {solved} N"
        );
    }

    /// The arrows add up: strips, thrust, struts and the ground make the force the airframe was given, and with
    /// the weight they make the net force, which is its mass times its acceleration.
    #[test]
    fn the_arrows_add_up_to_the_net_force() {
        let dec17 = FlyerDynamicCard::kitty_hawk_dec17_1903();
        for (flyer, air) in [cruising(), flown(dec17, 12.07, false, 120)] {
            let arrows = air.forces().unwrap();
            let total = |wanted: &[Arrow]| {
                arrows
                    .iter()
                    .filter(|(what, ..)| wanted.contains(what))
                    .fold([0.0; 3], |sum, (_, _, f)| v3_add(sum, *f))
            };
            let parts = total(&[
                Arrow::Lift,
                Arrow::Drag,
                Arrow::Thrust,
                Arrow::Weight,
                Arrow::Ground,
                Arrow::Struts,
            ]);
            let net = total(&[Arrow::Net]);
            let weight = flyer.snapshot().weight_n;
            println!("parts {parts:?} N, net {net:?} N");
            assert!(
                v3_norm(v3_sub(parts, net)) < 0.005 * weight,
                "{parts:?} is not {net:?}"
            );
            let (now, before) = (air.now.as_ref().unwrap(), air.before.as_ref().unwrap());
            let gained = v3_scale(
                v3_sub(now.velocity, before.velocity),
                1.0 / (now.time_s - before.time_s),
            );
            let pushed = v3_scale(net, GRAVITY_MPS2 / weight);
            assert!(
                v3_norm(v3_sub(gained, pushed)) < 0.02,
                "{gained:?} is not {pushed:?} m/s^2"
            );
        }
    }

    /// Away from the lines the vortices neither make nor lose air; behind the wings it sinks, and in a
    /// propeller's stream it is blown aft.
    #[test]
    fn the_air_sinks_behind_the_wings_and_keeps_its_volume() {
        let (_, air) = cruising();
        let at = |arm| air.to_world(arm).unwrap();
        for arm in [[-9.0, 0.7, 0.0], [4.0, 2.0, -1.0], [-4.0, 7.2, 0.5]] {
            let spreading = air.spreading(at(arm)).unwrap();
            assert!(spreading.abs() < 1.0e-4, "{spreading:e} 1/s at {arm:?}");
        }
        let behind = air.velocity(at([-9.0, 0.7, 0.0])).unwrap();
        assert!(behind.wings[2] > 0.3, "it sinks at {} m/s", behind.wings[2]);
        assert_eq!(behind.propellers[0].abs() + behind.propellers[2].abs(), 0.0);
        // The disks are 1.5 m aft of the centre of gravity, 1.6 m to either side and 0.6 m above it.
        let stream = air.velocity(at([-2.2, 1.6, -0.6])).unwrap();
        assert!(
            stream.propellers[0] < -0.5,
            "blown aft at {:?}",
            stream.propellers
        );
        assert!(air.velocity([f64::NAN, 0.0, 0.0]).is_err());

        // Far off to the side the aircraft adds next to nothing, and from aboard the air comes past at the airspeed.
        let far = at([0.0, 60.0, -20.0]);
        assert!(v3_norm(air.seen(far, Seen::Added).unwrap()) < 0.05);
        let past = v3_norm(air.seen(far, Seen::FromAboard).unwrap());
        assert!((11.0..16.0).contains(&past), "{past} m/s");
        let over_ground = air.seen(far, Seen::FromTheGround).unwrap();
        assert!(
            (over_ground[0] + 5.0).abs() < 0.05,
            "a headwind of 5 m/s is {over_ground:?}"
        );
    }

    /// Still air stays put while the aircraft moves on, smoke far from it goes with the wind, and a
    /// streamline follows the flow past the aircraft.
    #[test]
    fn smoke_goes_with_the_air() {
        let (_, air) = cruising();
        let (now, before) = (air.now.as_ref().unwrap(), air.before.as_ref().unwrap());
        let dt = now.time_s - before.time_s;
        let far = [0.0, 300.0, -150.0];
        let mut smoke = [far];
        assert!(air.carry(&mut smoke).unwrap());
        let moved = v3_scale(v3_sub(smoke[0], far), 1.0 / dt);
        assert!(
            v3_norm(v3_sub(moved, now.wind)) < 0.02,
            "{moved:?} in a wind of {:?}",
            now.wind
        );

        // Near the wings, against many small steps in the world frame.
        let start = air.to_world([-3.0, 5.8, 0.6]).unwrap();
        let mut near = [start];
        assert!(air.carry(&mut near).unwrap());
        let middle = air.between(before, now).unwrap();
        let mut slow = start;
        for _ in 0..200 {
            let v = air.flow(&middle, slow, TRACE_CORE_M).unwrap().total();
            slow = v3_add(slow, v3_scale(v, dt / 200.0));
        }
        let (went, apart) = (
            v3_norm(v3_sub(near[0], start)),
            v3_norm(v3_sub(near[0], slow)),
        );
        assert!(
            apart < 0.03 * went,
            "{near:?} and {slow:?}: {apart} m of {went} m"
        );

        let mut line = Vec::new();
        air.streamline(air.to_world([4.0, 0.7, -0.3]).unwrap(), 0.25, 60, &mut line)
            .unwrap();
        assert_eq!(line.len(), 61);
        let run = v3_sub(line[60], line[0]);
        assert!(run[0] < -12.0, "it runs aft: {run:?} m");
        assert!(
            line.windows(2)
                .all(|p| (v3_norm(v3_sub(p[1], p[0])) - 0.25).abs() < 0.01)
        );

        // A jump in a replay is not smoke moving.
        let mut jumped = air.clone();
        jumped.before.as_mut().unwrap().time_s -= 5.0;
        assert!(!jumped.carry(&mut near).unwrap());
    }

    /// Kelvin and Helmholtz: a vortex line does not end in the air. What all the legs carry aft adds up to
    /// nothing. Both wings shed their strongest legs at the tips; the lower wing, close under the canard's wake,
    /// loses a good part of the lift of its middle and sheds another pair of legs where that wake ends.
    #[test]
    fn the_legs_carry_off_what_the_wing_binds() {
        let (_, air) = cruising();
        let lines = air.vortex_lines(30.0).unwrap();
        let bound: f64 = lines.iter().filter(|l| !l.0).map(|l| l.3.abs()).sum();
        let legs: Vec<_> = lines.iter().filter(|l| l.0).collect();
        let left_over: f64 = legs.iter().map(|l| l.3).sum();
        assert!(bound > 10.0, "{bound} m^2/s are bound");
        assert!(
            left_over.abs() < 1.0e-9 * bound,
            "{left_over} of {bound} m^2/s"
        );
        // The front row of each wing: 8 strips over 12.29 m, the upper 1.89 m above the lower.
        let row = |strips: std::ops::Range<usize>| -> Vec<f64> {
            let m = air.shown().unwrap();
            let mut row = vec![0.0; 8];
            for (v, &(_, _, circulation)) in air.lattice.vortices().iter().zip(m.vortices.bound()) {
                if strips.contains(&v.strip) {
                    row[v.strip - strips.start] += circulation;
                }
            }
            row
        };
        let (lower, upper) = (row(0..8), row(8..16));
        println!(
            "circulation by strip, tip to tip: lower wing {lower:.2?}, upper wing {upper:.2?} m^2/s"
        );
        let shed = |row: &[f64]| -> Vec<f64> {
            let mut edge = vec![row[0]];
            edge.extend(row.windows(2).map(|w| (w[1] - w[0]).abs()));
            edge.push(row[7]);
            edge
        };
        let upper_edge = shed(&upper);
        for tip in [0, 8] {
            assert!(
                upper_edge[1..8].iter().all(|e| 2.0 * e < upper_edge[tip]),
                "{upper_edge:?}"
            );
        }
        for (middle, beside) in [(3, 2), (4, 5)] {
            assert!(lower[middle] < 0.85 * lower[beside], "{lower:?}");
            // The upper wing feels the same wake from farther away: it loses 7 %, the lower wing 41 %.
            assert!(upper[middle] > 0.9 * upper[beside], "{upper:?}");
        }
        let lower_edge = shed(&lower);
        for wake_edge in [3, 5] {
            assert!(
                lower_edge[wake_edge] > 1.5 * lower_edge[2],
                "{lower_edge:?}"
            );
            assert!(
                lower_edge[wake_edge] > 4.0 * upper_edge[wake_edge],
                "{lower_edge:?}, {upper_edge:?}"
            );
        }
        assert!(
            legs.iter().all(|l| l.2[2] <= 1.0e-9),
            "no leg is drawn under the ground"
        );
    }

    #[test]
    fn a_record_that_is_not_one_is_refused() {
        let (flyer, mut air) = cruising();
        let mut words = vec![0.0; air.record_len()];
        flyer.air_into(&mut words).unwrap();
        assert!(air.show(&words[1..]).is_err());
        assert!(flyer.air_into(&mut words[1..]).is_err());
        words[20] = f64::NAN;
        assert!(air.show(&words).is_err());
        let empty = FlyerAir::new(&FlyerDynamicCard::airborne_trim_cruise(true)).unwrap();
        assert!(empty.velocity([0.0; 3]).is_err());
    }
}
