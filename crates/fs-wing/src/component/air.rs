//! The air a lifting surface sets in motion: the velocity of the same
//! horseshoe vortices, and their images in the ground, that its loads come from.
//!
//! The wake is the component's own prescribed one: straight legs trailing aft
//! in the body frame. It neither sinks nor rolls up, whatever the air between
//! the legs does.

use super::{
    LiftingSurfaceComponent, LiftingSurfaceError, SectionModel, WorldGroundPlane, add, cross, dot,
    norm, normalize_unit_quat_if_drifted, quat_norm2, quat_rotate_b2w, quat_rotate_w2b, scale, sub,
};
use crate::images::GroundPlane;

/// One horseshoe vortex: a bound segment, and two legs trailing aft from its ends.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LatticeVortex {
    /// The strip whose circulation it carries.
    pub strip: usize,
    /// Its share of that circulation; the shares of a strip sum to one.
    pub share: f64,
    /// First end of the bound segment, in the frame of the component's panels [m].
    pub a: [f64; 3],
    /// Second end [m].
    pub b: [f64; 3],
}

/// The vortices of a [`LiftingSurfaceComponent`], kept apart from it so that
/// the flow can be asked for while the component belongs to a system.
#[derive(Clone, Debug)]
pub struct LatticeAir {
    vortices: Vec<LatticeVortex>,
    corners: Vec<([f64; 3], [f64; 3], [f64; 3])>,
    strips: usize,
    wake_dir_body: [f64; 3],
    cg_m: [f64; 3],
    world_ground: Option<WorldGroundPlane>,
}

impl<S: SectionModel> LiftingSurfaceComponent<S> {
    /// This surface's vortices, as a source of air velocity at any point.
    ///
    /// # Errors
    /// [`LiftingSurfaceError::Invalid`] with a prepared [`GroundPlane`]
    /// (`LiftingSurfaceConfig::ground`), whose shares move with the pose. Free
    /// air and [`WorldGroundPlane`] are covered.
    pub fn air(&self) -> Result<LatticeAir, LiftingSurfaceError> {
        if self.ground.is_some() {
            return Err(LiftingSurfaceError::Invalid(
                "the air over a prepared ground plane is not available; use world_ground",
            ));
        }
        let vortices = self
            .panels
            .iter()
            .enumerate()
            .map(|(i, panel)| {
                let (a, b) = self.panel_pts.get(i).map_or_else(
                    || {
                        let middle = add(panel.arm_m, self.cg_m);
                        let half = scale(panel.seg_m, 0.5);
                        (sub(middle, half), add(middle, half))
                    },
                    |&(a, b, _)| (a, b),
                );
                LatticeVortex {
                    strip: panel.strip,
                    share: panel.row_ratio,
                    a,
                    b,
                }
            })
            .collect();
        Ok(LatticeAir {
            vortices,
            corners: self.panel_pts.clone(),
            strips: self.strips.len(),
            wake_dir_body: self.wake_dir_body,
            cg_m: self.cg_m,
            world_ground: self.world_ground,
        })
    }
}

impl LatticeAir {
    /// The horseshoe vortices, in panel order.
    #[must_use]
    pub fn vortices(&self) -> &[LatticeVortex] {
        &self.vortices
    }

    /// The unit direction in which the legs trail, in the body frame.
    #[must_use]
    pub fn wake_aft_body(&self) -> [f64; 3] {
        scale(self.wake_dir_body, -1.0)
    }

    /// The flow at one pose, for the strip circulations of an accepted state
    /// ([`super::LiftingSurfaceState::gamma_anchor`]).
    ///
    /// # Errors
    /// [`LiftingSurfaceError`] for a wrong number of circulations, a value that
    /// is not finite, an orientation that is not a unit quaternion, or a pose
    /// the ground plane refuses.
    pub fn at(
        &self,
        position_world: [f64; 3],
        orientation: [f64; 4],
        gamma: &[f64],
    ) -> Result<AirAtPose, LiftingSurfaceError> {
        if gamma.len() != self.strips {
            return Err(LiftingSurfaceError::Invalid(
                "one circulation per strip is needed",
            ));
        }
        if !(gamma.iter().chain(&position_world).chain(&orientation)).all(|v| v.is_finite()) {
            return Err(LiftingSurfaceError::NonFinite);
        }
        if (quat_norm2(orientation) - 1.0).abs() > 1.0e-6 {
            return Err(LiftingSurfaceError::Invalid(
                "the orientation must be a unit quaternion",
            ));
        }
        let orientation = normalize_unit_quat_if_drifted(orientation);
        let ground = self
            .world_ground
            .map(|plane| plane.body_plane(position_world, orientation, self.cg_m, &self.corners))
            .transpose()?;
        Ok(AirAtPose {
            // The component's circulation gives its own velocity relative to the air. The air moves the other way.
            lines: self
                .vortices
                .iter()
                .map(|v| (v.a, v.b, -gamma[v.strip] * v.share))
                .collect(),
            wake_dir_body: self.wake_dir_body,
            cg_m: self.cg_m,
            position_world,
            orientation,
            ground,
        })
    }
}

/// The flow of a [`LatticeAir`] at one instant.
#[derive(Clone, Debug)]
pub struct AirAtPose {
    /// Ends of the bound segments, and the circulation of the air about each from the first to the second [m^2/s].
    lines: Vec<([f64; 3], [f64; 3], f64)>,
    wake_dir_body: [f64; 3],
    cg_m: [f64; 3],
    position_world: [f64; 3],
    orientation: [f64; 4],
    ground: Option<GroundPlane>,
}

impl AirAtPose {
    /// A world point in the frame of the component's panels.
    #[must_use]
    pub fn to_panels(&self, point_world: [f64; 3]) -> [f64; 3] {
        add(
            quat_rotate_w2b(self.orientation, sub(point_world, self.position_world)),
            self.cg_m,
        )
    }

    /// A point of the component's panels in the world.
    #[must_use]
    pub fn to_world(&self, point_panels: [f64; 3]) -> [f64; 3] {
        add(
            quat_rotate_b2w(self.orientation, sub(point_panels, self.cg_m)),
            self.position_world,
        )
    }

    /// The bound segments in panel order: their ends in the frame of the panels [m], and the circulation of the
    /// air about each, right-handed from the first end to the second [m^2/s].
    #[must_use]
    pub fn bound(&self) -> &[([f64; 3], [f64; 3], f64)] {
        &self.lines
    }

    /// Velocity the vortices and their images give the air at a world point, in world axes [m/s].
    ///
    /// With `core_m = 0` this is the flow the loads are computed in, which
    /// grows without limit towards a vortex line. A positive `core_m` weakens
    /// each line at a distance `d` by `d^2 / (d^2 + core_m^2)`, so that a path
    /// traced through the flow does not jump when it meets one.
    #[must_use]
    pub fn velocity_world(&self, point_world: [f64; 3], core_m: f64) -> [f64; 3] {
        let p = self.to_panels(point_world);
        let mut sum = [0.0_f64; 3];
        for &(a, b, circulation) in &self.lines {
            if circulation == 0.0 {
                continue;
            }
            let mut v = horseshoe(p, a, b, self.wake_dir_body, core_m);
            if let Some(ground) = &self.ground {
                v = add(
                    v,
                    horseshoe(
                        p,
                        ground.mirror_point(b),
                        ground.mirror_point(a),
                        ground.mirror_vector(self.wake_dir_body),
                        core_m,
                    ),
                );
            }
            sum = add(sum, scale(v, circulation));
        }
        quat_rotate_b2w(self.orientation, sum)
    }
}

/// The unit horseshoe of [`crate::horseshoe_velocity_pub`], with a core.
fn horseshoe(p: [f64; 3], a: [f64; 3], b: [f64; 3], stream: [f64; 3], core_m: f64) -> [f64; 3] {
    if core_m == 0.0 {
        return crate::horseshoe_velocity_pub(p, a, b, stream);
    }
    let segment = |from: [f64; 3], to: [f64; 3]| -> [f64; 3] {
        let (r1, r2, r0) = (sub(p, from), sub(p, to), sub(to, from));
        let (n1, n2) = (norm(r1), norm(r2));
        if n1 == 0.0 || n2 == 0.0 {
            return [0.0; 3];
        }
        let across = cross(r1, r2);
        let below = dot(across, across) + core_m * core_m * dot(r0, r0);
        let k = (dot(r0, r1) / n1 - dot(r0, r2) / n2) / (4.0 * core::f64::consts::PI * below);
        scale(across, k)
    };
    // The length of the legs in `crate::horseshoe_velocity`.
    let far = scale(stream, -1.0e4);
    add(
        add(segment(add(a, far), a), segment(a, b)),
        segment(b, add(b, far)),
    )
}
