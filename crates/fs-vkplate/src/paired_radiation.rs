//! Two compact openings of one body radiating into one free field.
//!
//! A moving surface and a vent of the vessel behind it are two sources a short
//! way apart. Where they breathe together they radiate as one source of twice
//! the strength; where one draws in what the other pushes out, most of their
//! sound cancels and the motion rings on. A loudspeaker cone and its vent, the
//! two mouths of a duct, and a membrane over an open tube are the same case.
//! Charging each opening its own resistance, as if the other were far away,
//! misses both.
//!
//! For volume flows `U1`, `U2` a distance `d` apart in open gas, both small
//! against the wavelength, the pressure of one at the other is
//! `rho i w U exp(-i k d) / (4 pi d)` and each radiates `R0 = rho w^2 / (4 pi c)`
//! alone. In the sum `Us = U1 + U2` and the half difference
//! `Q = (U1 - U2) / 2` the pair is two separate loads:
//!
//! ```text
//! Re Zs = R0 (1 + sinc kd) / 2       Re Zq = 2 R0 (1 - sinc kd)
//! Im Zs / w - Im Zq / (4 w) -> rho / (4 pi d)       (the mutual inertance)
//! ```
//!
//! Each load is one passive circuit in the time domain ([Load]): a compliance,
//! an inertance and a resistive arm in parallel. Both match the exact law at
//! low `kd`: `Zs` as a monopole, `Zq` as a dipole. `Zs` also matches the next
//! order when the openings are large enough for their spacing; smaller ones
//! leave it above the exact value by at most `(kd)^2 / 24`, and still smaller
//! ones are refused. Both have a positive real part at every frequency, so the
//! pair can only take energy away. Far above `kd` = 2 they fall below the
//! exact resistance.
//!
//! No claim: openings that are not small against the wavelength, scattering by
//! the body between them (the free-field path is used), a flange or a floor.
//!
//! Beranek and Mellow, Acoustics (2012), sections 4.1 and 7.
//! Levine and Schwinger, Phys. Rev. 73 (1948), for the single opening.

use crate::{GasState, Instrument};
use std::f64::consts::PI;

/// Share of the smaller opening's own exterior inertance that the two loads
/// carry. The rest stays with its owner, which keeps that owner's mass positive.
const CARRIED_SHARE: f64 = 0.8;
/// The smallest side compliance of either load, against the load's own time
/// constant. It makes the pressure a state and shifts the resistance by this
/// share of `(w tau)^2`.
const SIDE_COMPLIANCE: f64 = 0.05;

/// `1/Z = s C + 1/(s L) + 1/(R + 1/(s C'))`, driven by a volume.
#[derive(Clone, Debug)]
struct Load {
    inverse_compliance: f64,
    inverse_inertance: f64,
    resistance: f64,
    /// `1/C'`; zero leaves a plain resistor.
    inverse_arm_compliance: f64,
    /// Volume through the inertance at the integer step, its flow at the half step.
    volume: f64,
    flow: f64,
    /// Volume through the resistive arm and the load's pressure, one step behind.
    arm: f64,
    pressure: f64,
    radiated_j: f64,
}

impl Load {
    fn new(compliance: f64, inertance: f64, resistance: f64, inverse_arm_compliance: f64) -> Load {
        Load {
            inverse_compliance: 1.0 / compliance,
            inverse_inertance: 1.0 / inertance,
            resistance,
            inverse_arm_compliance,
            volume: 0.0,
            flow: 0.0,
            arm: 0.0,
            pressure: 0.0,
            radiated_j: 0.0,
        }
    }

    /// The pressure [Pa] at this integer step for the displaced volume [m^3].
    /// The arm takes a trapezoid step, the inertance a leapfrog one.
    fn advance(&mut self, displaced: f64, dt: f64) -> f64 {
        let half = 0.5 * dt / self.resistance;
        let (stiff, arm) = (self.inverse_compliance, self.inverse_arm_compliance);
        let next = (self.arm * (1.0 - half * arm)
            + half * (stiff * (displaced - self.volume) + self.pressure))
            / (1.0 + half * (stiff + arm));
        let through = (next - self.arm) / dt;
        self.radiated_j += dt * self.resistance * through * through;
        self.arm = next;
        self.pressure = stiff * (displaced - self.volume - next);
        self.flow += dt * self.pressure * self.inverse_inertance;
        self.volume += dt * self.flow;
        self.pressure
    }
}

/// The exterior load two openings share. See the module for the law.
#[derive(Clone, Debug)]
pub struct PairedRadiation {
    /// The moving surface's body and the cavity whose vent is the other opening.
    pub surface: usize,
    pub vent: usize,
    sum: Load,
    difference: Load,
}

impl PairedRadiation {
    /// What the outside air remembers of both openings, out or in (`suspended`).
    pub(crate) fn pass_on(&mut self, c: &mut crate::suspended::Carry) -> Result<(), String> {
        for load in [&mut self.sum, &mut self.difference] {
            for x in [&mut load.volume, &mut load.flow, &mut load.arm, &mut load.pressure, &mut load.radiated_j] { c.real(x)?; }
        }
        Ok(())
    }

    /// The loads for two openings `separation` [m] apart, of which the smaller
    /// exterior inertance is `inertance` [kg/m^4]. Returns also the inertance
    /// that both owners must give up, because the loads now carry it.
    fn loads(separation: f64, inertance: f64, gas: &GasState) -> Result<(Load, Load, f64), String> {
        let (rho, c) = (gas.density, gas.sound_speed);
        if !(separation.is_finite() && separation > 0.0 && inertance.is_finite() && inertance > 0.0) {
            return Err("paired radiation: need a positive separation and exterior inertance".into());
        }
        let mutual = rho / (4.0 * PI * separation);
        let carried = CARRIED_SHARE * inertance;
        if carried <= mutual {
            return Err(format!(
                "paired radiation: openings {separation} m apart are closer than their own size; they are not two compact sources"
            ));
        }
        // carried = Ls + Lq/4 and mutual = Ls - Lq/4.
        let (ls, lq) = (0.5 * (carried + mutual), 2.0 * (carried - mutual));
        // Sum: conductance from R0 / 2 on each side of Us, compliance from the
        // second-order term of (1 + sinc kd) / 2.
        let conductance = rho / (4.0 * PI * c * ls * ls);
        let (own, path) = ((conductance * ls).powi(2), (separation / c).powi(2) / 12.0);
        if own < 0.5 * path {
            return Err(format!(
                "paired radiation: openings {separation} m apart are too far for one compact pair of this size"
            ));
        }
        let compliance = (own - path).max(SIDE_COMPLIANCE * own) / (2.0 * ls);
        let sum = Load::new(compliance, ls, 1.0 / conductance, 0.0);
        // Difference: a sphere's oscillation, scaled to the pair's dipole.
        let tau = (rho * separation * separation / (6.0 * PI * c.powi(3) * lq)).cbrt();
        let resistance = 2.0 * lq / tau;
        let arm = tau / resistance;
        let difference = Load::new(SIDE_COMPLIANCE * arm, lq, resistance, 1.0 / arm);
        Ok((sum, difference, carried))
    }

    /// Pressure on the surface and on the vent for their outward displaced
    /// volumes [m^3], both against the outward motion.
    pub(crate) fn advance(&mut self, surface: f64, vent: f64, dt: f64) -> (f64, f64) {
        let sum = self.sum.advance(surface + vent, dt);
        let half = 0.5 * self.difference.advance(0.5 * (surface - vent), dt);
        (sum + half, sum - half)
    }

    /// Energy the pair has radiated so far [J].
    #[must_use]
    pub fn radiated_j(&self) -> f64 {
        self.sum.radiated_j + self.difference.radiated_j
    }

    /// Upper bound of the added squared rate [1/s^2] for the owners' inverse
    /// inertances [m^4/kg]. The resistive arms are implicit and add nothing.
    pub(crate) fn rate2(&self, surface: f64, vent: f64) -> f64 {
        let owners = surface + vent;
        self.sum.inverse_compliance * (owners + self.sum.inverse_inertance)
            + self.difference.inverse_compliance
                * (0.25 * owners + self.difference.inverse_inertance)
    }
}

impl Instrument {
    /// Let a moving surface and a cavity's vent, `separation` [m] apart,
    /// radiate into one free field. The pair becomes the only owner of both
    /// openings' net-volume radiation and takes over part of their exterior
    /// inertance, so neither may carry another such load.
    ///
    /// # Errors
    /// Refuses a started instrument, a missing opening, a second owner of the
    /// same radiation, or openings that are not a compact pair.
    pub fn attach_paired_radiation(
        &mut self,
        surface: usize,
        vent: usize,
        separation: f64,
    ) -> Result<(), String> {
        let refuse = |what: &str| Err(format!("paired radiation: {what}"));
        if self.step_index != 0 {
            return refuse("attach it before the first step");
        }
        if !self.frames.is_empty() { return refuse("it does not know the motion of a frame that was set free"); }
        let gas = self.gas;
        let Some(body) = self.bodies.get(surface) else {
            return refuse("no such surface");
        };
        let Some(port) = self.cavities.get(vent).and_then(|c| c.port.as_ref()) else {
            return refuse("that cavity has no vent");
        };
        if self.rads.iter().any(|r| r.bodies.contains(&surface))
            || self.rad_dipole.as_ref().is_some_and(|r| r.heads.0 == surface || r.heads.1 == surface)
            || self.has_mutual_radiation()
            || port.resistance != 0.0
            || port.has_baffled_radiation()
            || self.paired_radiation.iter().any(|p| p.surface == surface || p.vent == vent)
        {
            return refuse("an opening's radiation already has an owner");
        }
        if body.area <= 0.0 || body.air_mass <= 0.0 {
            return refuse("the surface carries no exterior air mass to share");
        }
        let (surface_area, port_area) = (body.area, port.area);
        let own_surface = body.air_mass / (surface_area * surface_area);
        let own_vent = gas.density * port.exterior_end_correction / port_area;
        let (mut sum, mut difference, carried) =
            PairedRadiation::loads(separation, own_surface.min(own_vent), &gas)?;
        // Start in equilibrium with whatever is displaced already.
        let displaced = body.w.iter().sum::<f64>() * body.h * body.h;
        let port_x = port.x;
        sum.volume = displaced + port_x;
        difference.volume = 0.5 * (displaced - port_x);
        let body = &mut self.bodies[surface];
        body.air_mass -= carried * surface_area * surface_area;
        body.kc = 0.0; // the implicit air mass is prepared with the update coefficients
        let port = self.cavities[vent].port.as_mut().expect("checked above");
        let length = carried * port_area / gas.density;
        port.length -= length;
        port.exterior_end_correction -= length;
        self.paired_radiation.push(PairedRadiation { surface, vent, sum, difference });
        self.prepared = false;
        Ok(())
    }

    /// Energy the paired openings have sent into the far field [J].
    pub fn paired_radiated_j(&self) -> f64 {
        self.paired_radiation.iter().map(PairedRadiation::radiated_j).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Body, Cavity, Link, Port, standard_gas};

    const RATE: f64 = 192_000.0;

    /// Mean radiated power of two prescribed flows against the exact pair,
    /// `R0/2 (U1^2 + U2^2 + 2 U1 U2 sinc kd)`, from far below to about `kd` = 2.
    #[test]
    fn prescribed_flows_radiate_the_exact_pairs_power() {
        let gas = standard_gas();
        let (separation, radius) = (0.2, 0.09);
        let inertance = gas.density * 0.6133 / (PI * radius);
        for hz in [60.0, 150.0, 300.0, 500.0] {
            for (first, second) in [(1.0, 1.0), (1.0, -1.0), (1.0, 0.0), (0.4, -1.0)] {
                let (sum, difference, _) =
                    PairedRadiation::loads(separation, inertance, &gas).unwrap();
                let mut pair = PairedRadiation { surface: 0, vent: 0, sum, difference };
                let omega = 2.0 * PI * hz;
                let cycle = (RATE / hz).round() as usize;
                let mut start = 0.0;
                for step in 0..40 * cycle {
                    if step == 30 * cycle {
                        start = pair.radiated_j();
                    }
                    let x = (omega * step as f64 / RATE).sin() / omega;
                    pair.advance(first * x, second * x, 1.0 / RATE);
                }
                let power = (pair.radiated_j() - start) * RATE / (10 * cycle) as f64;
                let alone = gas.density * omega * omega / (4.0 * PI * gas.sound_speed);
                let kd = omega * separation / gas.sound_speed;
                let exact = 0.5
                    * alone
                    * (first * first + second * second + 2.0 * first * second * kd.sin() / kd);
                assert!(
                    (power / exact - 1.0).abs() < 0.12,
                    "{hz} Hz, flows {first} and {second}: {power:.4e} W against {exact:.4e} W"
                );
            }
        }
    }

    const SPRING: f64 = 36_000.0;
    const BOX: f64 = 7.5e-4;

    /// A small vented loudspeaker: a sprung 2 g cone over a stiff little box
    /// whose vent opens 0.2 m from it.
    fn loudspeaker(paired: bool) -> Instrument {
        let mut ins = Instrument::new(RATE);
        let mut cone = Body::point("cone", 0.002);
        let area = PI * 0.08 * 0.08;
        cone.h = area.sqrt();
        cone.area = area;
        cone.air_mass = 8.0 * ins.gas.density * 0.08_f64.powi(3) / 3.0;
        let cone = ins.add(cone);
        ins.links.push(Link { a: (cone, 0), b: None, k: SPRING, c: 0.0 });
        let port = Port::new(0.05, 0.02, [0.2, 0.0, 0.0], 1.0);
        ins.cavities.push(Cavity { heads: vec![cone], volume: BOX, port: Some(port) });
        if paired {
            ins.attach_paired_radiation(cone, 0, 0.2).unwrap();
        }
        ins
    }

    /// Release the cone 1 mm out. Returns the energy given [J], the largest
    /// excursion over the last 20 ms [m] and the instrument.
    fn release(mut ins: Instrument, seconds: f64) -> (f64, f64, Instrument) {
        let out = 1e-3;
        let body = &mut ins.bodies[0];
        body.w[0] = out;
        body.wp[0] = out;
        let volume = body.h * body.h * out;
        if let Some(pair) = ins.paired_radiation.first_mut() {
            // The outside gas is at rest around the released pose.
            pair.sum.volume = volume;
            pair.difference.volume = 0.5 * volume;
        }
        let gas = ins.gas;
        let given = 0.5 * SPRING * out * out
            + 0.5 * gas.density * gas.sound_speed.powi(2) / BOX * volume * volume;
        assert!(ins.stability().0 < 0.5);
        let steps = (seconds * RATE) as usize;
        let mut late = 0.0_f64;
        for step in 0..steps {
            ins.step(&mut []);
            if step + (0.02 * RATE) as usize > steps {
                late = late.max(ins.bodies[0].w[0].abs());
            }
        }
        (given, late, ins)
    }

    /// Nothing else is lost here, so everything the cone was given must leave
    /// as sound.
    #[test]
    fn a_vented_loudspeaker_radiates_all_it_was_given() {
        let (given, late, ins) = release(loudspeaker(true), 2.0);
        let radiated = ins.paired_radiation[0].radiated_j();
        assert!(late < 1e-6, "still moving {late:.3e} m");
        assert!(
            (radiated / given - 1.0).abs() < 1e-4,
            "{radiated:.8e} J radiated of {given:.8e} J"
        );
    }

    /// Below the vent's tuning the vent draws in what the cone pushes out. The
    /// two sounds mostly cancel, so the tone outlives one that pays for each
    /// opening as if it were alone.
    #[test]
    fn below_its_tuning_the_vent_cancels_the_cone() {
        let (_, paired, _) = release(loudspeaker(true), 0.15);
        let mut alone = loudspeaker(false);
        let resistance = crate::RadDamp::monopole(vec![], 272.0, &alone.gas).resistance;
        alone.rads.push(crate::RadDamp { bodies: vec![0], resistance });
        alone.cavities[0].port.as_mut().unwrap().resistance = resistance;
        let (_, separate, _) = release(alone, 0.15);
        assert!(paired > 3.0 * separate, "{paired:.3e} m paired, {separate:.3e} m apart");
    }

    #[test]
    fn refuses_a_second_owner_and_openings_that_are_not_a_pair() {
        let mut ins = loudspeaker(true);
        assert!(ins.attach_paired_radiation(0, 0, 0.2).is_err());
        assert!(loudspeaker(false).attach_paired_radiation(0, 0, 0.02).is_err());
        assert!(loudspeaker(false).attach_paired_radiation(0, 0, 3.0).is_err());
        assert!(loudspeaker(false).attach_paired_radiation(0, 0, f64::NAN).is_err());
        assert!(loudspeaker(false).attach_paired_radiation(1, 0, 0.2).is_err());
        let mut sealed = loudspeaker(false);
        sealed.cavities[0].port = None;
        assert!(sealed.attach_paired_radiation(0, 0, 0.2).is_err());
        let mut owned = loudspeaker(false);
        owned.cavities[0].port.as_mut().unwrap().resistance = 1.0;
        assert!(owned.attach_paired_radiation(0, 0, 0.2).is_err());
    }
}
