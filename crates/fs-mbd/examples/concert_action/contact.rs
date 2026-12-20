//! Local normal modes of an articulated, tendon-driven limb on a lever.
//!
//! Generalized coordinates are normal travel of the distal bone and travel
//! at the reference point of the lever. Positive down, forces SI. The
//! posture and pulley ratios are fixed during each contact. The app supplies
//! motor lengths. The time owner supplies all integration and event location.
use fs_mbd::articulated::tendon::eval_pull_only_damped_cable;
use fs_time::adaptive::{
    AdaptiveState, AdaptiveStatus, PiController,
    events::{
        EventDirection, InitialEvent,
        multiple::{
            EventOrder, EventSetAdvance, EventSetOptions, EventSpec, rk45_until_any_event_observed,
        },
    },
};

/// Finite layers on a convex cap. Equal pressure p, through-thickness
/// shortening h*p/(p+E) in each layer. Solve their sum for p using the
/// positive quadratic root. No attraction in separation. The pressure is an
/// effective normal stress, not a local FE stress. Area grows on contact.
#[derive(Clone, Copy)]
pub struct Pad {
    pub skin_m: f64,
    pub pulp_m: f64,
    pub skin_pa: f64,
    pub pulp_pa: f64,
    pub radius_m: f64,
    pub area_m2: f64,
    pub loss_s_m: f64,
}

#[derive(Default, Clone, Copy)]
pub struct Patch {
    pub skin_m: f64,
    pub pulp_m: f64,
    pub area_m2: f64,
    pub force: f64,
}

impl Pad {
    pub fn contact(self, compression: f64, velocity: f64) -> Patch {
        if compression <= 0. {
            return Patch::default();
        }
        let h = self.skin_m + self.pulp_m;
        // Finite continuation for *trial* stages of the explicit solver.
        // A published sample at this compression is refused.
        let d = compression.min(h * 0.985);
        let a = h - d;
        let b = self.skin_m * self.pulp_pa + self.pulp_m * self.skin_pa
            - d * (self.skin_pa + self.pulp_pa);
        let c = d * self.skin_pa * self.pulp_pa;
        let root = (b * b + 4. * a * c).sqrt();
        let p = if b >= 0. {
            2. * c / (b + root)
        } else {
            (root - b) / (2. * a)
        };
        let area = (std::f64::consts::PI * self.radius_m * d).min(self.area_m2);
        Patch {
            skin_m: self.skin_m * p / (p + self.skin_pa),
            pulp_m: self.pulp_m * p / (p + self.pulp_pa),
            area_m2: area,
            force: area * p * (1. + self.loss_s_m * velocity).max(0.),
        }
    }
}

#[derive(Clone, Copy)]
pub struct Limb {
    pub pad: Pad,
    pub mass_kg: f64,
    /// Moment arm divided by the endpoint normal Jacobian (m/m).
    pub flexion: f64,
    pub extension: f64,
    /// Project the collateral/volar plate restoring couple through this Jacobian.
    pub jacobian: f64,
    pub ligament_nm_rad: f64,
    pub tendon_n_m: f64,
    pub tendon_ns_m: f64,
    pub cocontraction_n: f64,
}

#[derive(Clone, Copy)]
pub struct Lever {
    pub arm: f64,
    pub mass_kg: f64,
    pub travel_m: f64,
    pub return_n: f64,
    pub spring_n_m: f64,
    pub resistance_n: f64,
    pub bearing_ns_m: f64,
    pub cushion_n_m: f64,
    pub rail_ns_m: f64,
}

#[derive(Default, Clone, Copy)]
pub struct Forces {
    pub patch: Patch,
    pub flexor: f64,
    pub extensor: f64,
    pub ligament_nm: f64,
    pub bone_n: f64,
    pub lever_n: f64,
}

/// (displacement, velocity) of the motor's rest trajectory, reflected
/// through its pulleys to the tip. This does not prescribe the tip position.
pub type Command = (f64, f64);
pub type State = [f64; 4];

#[derive(Clone, Copy)]
pub struct Mechanism {
    pub limb: Limb,
    pub lever: Lever,
}

impl Mechanism {
    pub fn forces(&self, u: &[f64], (target, speed): Command) -> Forces {
        let (bone, v, q, w) = (u[0], u[1], u[2], u[3]);
        let a = self.limb;
        let l = self.lever;
        // Equal and opposite on the skin and key. The normal speed
        // and force transform by the same lever factor (virtual work).
        let patch = a.pad.contact(bone - q * l.arm, v - w * l.arm);
        let pull = |ratio: f64| {
            let extension =
                a.cocontraction_n / (ratio.abs() * a.tendon_n_m) + ratio * (target - bone);
            eval_pull_only_damped_cable(
                extension,
                ratio * (speed - v),
                0.,
                a.tendon_n_m,
                a.tendon_ns_m,
            )
            .tension
        };
        let flexor = pull(a.flexion);
        let extensor = pull(-a.extension);
        let theta = bone / a.jacobian;
        let ligament_nm = -a.ligament_nm_rad * theta * (1. + 5. * theta * theta);
        let drive = a.flexion * flexor - a.extension * extensor + ligament_nm / a.jacobian;
        // Preloaded upper rest and a compressible, dissipative punching
        // at the lower stop. The regularized bearing drag always opposes w.
        // The back rail cloth arrests the returning key. A unilateral
        // critically damped support, with a fixed lining coefficient
        // irrespective of the hammer reflected through the jack.
        let top = if l.cushion_n_m * q <= l.return_n {
            (l.return_n - l.cushion_n_m * q - l.rail_ns_m * w).max(0.)
        } else {
            0.
        };
        let bottom = l.cushion_n_m * (q - l.travel_m).max(0.) * (1. + 4. * w).max(0.);
        let return_force = l.return_n
            + l.spring_n_m * q
            + l.bearing_ns_m * w
            + l.resistance_n * w / (w * w + 0.002_f64.powi(2)).sqrt();
        Forces {
            patch,
            flexor,
            extensor,
            ligament_nm,
            bone_n: drive - patch.force,
            lever_n: l.arm * patch.force - return_force + top - bottom,
        }
    }

    /// Advance until a rising crossing, or for a fixed duration without a
    /// crossing. Sample the solver's accepted dense output at absolute times.
    pub fn advance(
        &self,
        state: &mut AdaptiveState,
        end: f64,
        event: Option<f64>,
        drive: impl Fn(f64) -> Command,
        mut samples: Option<&mut Samples>,
    ) -> Result<bool, String> {
        let spec = [EventSpec {
            id: 0,
            direction: EventDirection::Rising,
            initial: InitialEvent::Ignore,
        }];
        let dt_max = if event.is_some() { 0.0006 } else { 0.001 };
        let options = EventSetOptions {
            max_step: dt_max,
            scan_substeps: 1,
            time_tolerance: 1.0e-9,
            max_iterations: 40,
            order: EventOrder::RequireSeparated,
        };
        let result = rk45_until_any_event_observed(
            state,
            &|t, u, du| {
                let f = self.forces(u, drive(t));
                du[0] = u[1];
                du[1] = f.bone_n / self.limb.mass_kg;
                du[2] = u[3];
                du[3] = f.lever_n / self.lever.mass_kg;
            },
            &|_, _, u| u[2] - event.unwrap_or_default(),
            if event.is_some() { &spec } else { &[] },
            end,
            2e-5,
            1e-8,
            &PiController::default(),
            100_000,
            &options,
            &mut || false,
            &mut |step, cut| {
                if let Some(output) = samples.as_deref_mut() {
                    while output.next() <= cut {
                        let time = output.next();
                        let mut u = [0.; 4];
                        step.evaluate_into(time, &mut u)?;
                        let f = self.forces(&u, drive(time));
                        output.data.push((u, f));
                    }
                }
                Ok(())
            },
        )
        .map_err(|e| e.to_string())?;
        match result {
            EventSetAdvance::Event(_) => Ok(true),
            EventSetAdvance::Stopped(progress) if progress.status == AdaptiveStatus::ReachedEnd => {
                Ok(false)
            }
            EventSetAdvance::Stopped(progress) => Err(format!(
                "contact step stopped at {} s: {progress:?}",
                state.t
            )),
        }
    }
}

/// Observations include the initial sample. A single instance may straddle
/// an event and a change in inertia, without a duplicated boundary sample.
pub struct Samples {
    pub rate: f64,
    pub data: Vec<(State, Forces)>,
}

impl Samples {
    pub fn next(&self) -> f64 {
        self.data.len() as f64 / self.rate
    }
}
