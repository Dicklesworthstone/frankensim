//! Sound that an absorbing face takes out of an enclosed gas.
//!
//! The lining of an engine's hood, a carpet in a room, the foam in an ear muff, the baffles of a ventilation duct
//! and a pillow in a bass drum are one case: a porous layer on a rigid back faces a gas whose standing waves the
//! instrument keeps ([`crate::AirModes`]). The gas moves in and out of the pores and leaves its energy there. A
//! resistance laid on a moving wall ([`crate::pillow`]) is another loss: it acts on the wall and never on the gas
//! behind it.
//!
//! The face answers the pressure at each place alone, with the normal admittance `Y = 1 / Z` of the layer's measured
//! card ([`fs_material::porous::PorousCard::surface_impedance_rigid`]). A standing wave `psi` of pressure amplitude
//! `P` pushes the volume rate `G P` into it,
//!
//! ```text
//! G = Re Y(omega) int psi^2 dS,      sigma = kappa G / 2,
//! ```
//!
//! with `Y` read at the wave's own frequency and the integral over the face. `kappa` is the wave's gas spring, so
//! this is one dashpot in series with that spring. It is solved with the wave's own pressure at the middle of the
//! step: it can only take energy, and it brings no limit on the step.
//!
//! How good the first order is, against the exact ring-down of a closed tube with the layer at one end,
//! `tan(k L) = i b`, `b = rho c Y`: the rate is `(c / L) Re artanh b` and here `(c / L) Re b`. For the fleece of
//! [`fs_material::porous::PorousCard::pinta_fleece_foam02`] in a tube of 1 m the two agree within 3 % while `|b|`
//! stays below 0.17. At 0.08 m of it this says 0.9 to 1.4 times the exact rate, and the worst place is a layer of
//! about a fifth of the wave (1.8 times): there it tells that a wave is gone soon, and not how soon.
//!
//! All this is for a layer that lies outside the volume of the waves. Where a filling takes a part of that volume,
//! the waves here still keep the whole of it, and the rate comes out too low by about the ratio of the whole to the
//! part left free. Against the exact ring-down of a column of gas over the same fleece, as deep and as high as a lying
//! drum of 0.22 m radius holds them in the mean: 0.6 to 1.25 of the exact rate for a drum one fifth full, 0.3 to 0.4
//! for one half full, where a filling should not be described this way.
//!
//! A hard wall is the second kind of face: the planks of a barrel or a boat, the plaster of a stairwell, a tiled
//! duct, a drum's wooden shell. Such walls are known by what reverberation rooms measure, the share of a diffuse
//! field's energy that stays behind at one reflection ([`MeasuredWall`]). A wall that answers at each place alone with
//! the resistance `zeta rho c` keeps, over all directions,
//!
//! ```text
//! share = (8 / zeta^2) (1 + zeta - 2 ln(1 + zeta) - 1 / (1 + zeta)),
//! ```
//!
//! at most 0.951 and nearly `8 / zeta` for a hard one; `zeta` is found from the share. A measured share holds the
//! wall's own viscous and thermal skins as well. Where the waves already lose those ([`crate::AirLayers`]), their
//! diffuse share `(8 / (rho c)) ((2/3) (omega rho mu / 2)^(1/2) + (gamma - 1) (omega rho kappa / (2 c_p))^(1/2))` is
//! taken out first (the angular mean of Pierce's Eq. (10-4.16)), so that nothing is paid twice.
//!
//! No claim: the even pressure of a [`crate::Cavity`], which loses nothing to the face (a fleece 79 mm deep in the mean
//! under 0.32 m of gas would take 5 1/s of it at 45 Hz and 20 1/s at 100 Hz, times that spring's share of the energy);
//! a layer's card beyond the frequencies it was measured at, where its law is carried on ([`Layer::measured_hz`]);
//! the layer's springiness, which lowers a wave's frequency a little; waves that the face mixes with one
//! another; sound that runs along inside the layer; a frame that moves. The same slab solved in time, with all of
//! these but the last two, is `fs_couple`'s `CavityWallLining`; it solves every layer slice implicitly at each step.

use crate::{GasState, Instrument};
use fs_material::porous::{PorousAmbient, PorousCard};
use fs_math::c64::C64;
use std::f64::consts::PI;

/// Something that takes sound out of a gas at its face.
pub trait Absorbs {
    /// The volume rate that enters unit area for unit pressure, in step with the pressure [m/(Pa s)]. With
    /// `skins_apart` the gas already loses what its viscous and thermal skins take at a wall.
    ///
    /// # Errors
    /// What the face is known by does not reach this frequency or is no absorber.
    fn conductance(&self, gas: &GasState, hz: f64, skins_apart: bool) -> Result<f64, String>;
}

/// A hard wall known by the share of a diffuse field's energy that it keeps at one reflection.
#[derive(Clone, Debug, PartialEq)]
pub struct MeasuredWall {
    /// Frequency [Hz] and share, rising in frequency. Between two of them the share runs straight over the logarithm
    /// of the frequency; past either end it stays what it is there.
    shares: Vec<(f64, f64)>,
}

impl MeasuredWall {
    /// # Errors
    /// Refuses an empty table, frequencies that do not rise from above zero, and shares outside 0 to 0.95: no wall
    /// that answers at each place alone keeps more than 0.951 of a diffuse field.
    pub fn new(shares: Vec<(f64, f64)>) -> Result<Self, String> {
        let rising = shares.first().is_some_and(|(hz, _)| *hz > 0.0) && shares.windows(2).all(|w| w[0].0 < w[1].0);
        if !rising || shares.iter().any(|(hz, a)| !(hz.is_finite() && (0.0..=0.95).contains(a))) {
            return Err(format!("absorbing face: a wall's shares lie between 0 and 0.95 at rising frequencies, not {shares:?}"));
        }
        Ok(Self { shares })
    }

    /// The share kept at this frequency.
    #[must_use]
    pub fn share(&self, hz: f64) -> f64 {
        let after = self.shares.partition_point(|(f, _)| *f <= hz);
        if after == 0 {
            return self.shares[0].1;
        }
        let (f0, a0) = self.shares[after - 1];
        self.shares.get(after).map_or(a0, |&(f1, a1)| a0 + (a1 - a0) * (hz / f0).ln() / (f1 / f0).ln())
    }
}

/// The share of a diffuse field that a wall of the resistance `zeta rho c` keeps.
fn diffuse_share(zeta: f64) -> f64 {
    8.0 / (zeta * zeta) * (1.0 + zeta - 2.0 * zeta.ln_1p() - 1.0 / (1.0 + zeta))
}

/// The share of a diffuse field that the viscous and thermal skins at a rigid wall keep.
fn skins_share(gas: &GasState, hz: f64) -> f64 {
    let half = PI * hz * gas.density;
    let viscous = (half * gas.dynamic_viscosity).sqrt();
    let thermal = (half * gas.thermal_conductivity / gas.specific_heat_cp).sqrt();
    8.0 / (gas.density * gas.sound_speed) * (2.0 / 3.0 * viscous + (gas.gamma - 1.0) * thermal)
}

impl Absorbs for MeasuredWall {
    fn conductance(&self, gas: &GasState, hz: f64, skins_apart: bool) -> Result<f64, String> {
        if !(hz.is_finite() && hz > 0.0) {
            return Err(format!("absorbing face: no wall was measured at {hz} Hz"));
        }
        let share = self.share(hz) - if skins_apart { skins_share(gas, hz) } else { 0.0 };
        if share <= 0.0 {
            return Ok(0.0);
        }
        // On the hard side of its greatest share, at zeta = 1.567, the share only falls with the resistance.
        let (mut soft, mut hard) = (1.567f64, 16.0 / share);
        for _ in 0..200 {
            let middle = (soft * hard).sqrt();
            if middle <= soft || middle >= hard {
                break;
            }
            if diffuse_share(middle) > share { soft = middle } else { hard = middle }
        }
        Ok(1.0 / ((soft * hard).sqrt() * gas.density * gas.sound_speed))
    }
}

/// A porous layer on a rigid back.
#[derive(Clone, Debug)]
pub struct Layer {
    pub card: PorousCard,
    pub thickness_m: f64,
}

impl Layer {
    /// The frequencies the card was measured at [Hz]. Outside them its law is carried on, not refused.
    #[must_use]
    pub fn measured_hz(&self) -> (f64, f64) {
        self.card.valid_hz
    }

    /// The admittance of the face at this frequency [m/(Pa s)], `e^{+j omega t}`.
    ///
    /// # Errors
    /// The card's own refusals: its parameters, the frequency, the thickness.
    pub fn admittance(&self, gas: &GasState, hz: f64) -> Result<C64, String> {
        let ambient = PorousAmbient {
            rho0: gas.density,
            c0: gas.sound_speed,
            eta: gas.dynamic_viscosity,
            gamma: gas.gamma,
            p0: gas.pressure,
            prandtl: gas.prandtl,
        };
        let z = self
            .card
            .surface_impedance_rigid(ambient, 2.0 * PI * hz, self.thickness_m)
            .map_err(|e| format!("absorbing face: {} at {hz} Hz: {e}", self.card.name))?;
        let y = C64::ONE / z;
        if !(y.re.is_finite() && y.im.is_finite() && y.re >= 0.0) {
            return Err(format!("absorbing face: {} at {hz} Hz gives sound instead of taking it", self.card.name));
        }
        Ok(y)
    }
}

impl Absorbs for Layer {
    fn conductance(&self, gas: &GasState, hz: f64, _skins_apart: bool) -> Result<f64, String> {
        self.admittance(gas, hz).map(|y| y.re)
    }
}

/// One face on one set of enclosed waves.
#[derive(Clone, Debug)]
pub(crate) struct AbsorbingFace {
    air: usize,
    /// Per wave: the volume that enters per time and pressure amplitude [m^3/(Pa s)].
    leak: Vec<f64>,
    /// Per wave: the stiffness that answers within one step [Pa/m^3], the gas spring with its thermal arms.
    stiffness: Vec<f64>,
    /// Per wave: the volume that has entered, at the half steps [m^3].
    pub(crate) entered: Vec<f64>,
    pub(crate) taken_j: f64,
}

impl AbsorbingFace {
    pub(crate) fn air(&self) -> usize {
        self.air
    }

    /// The volume in the pores is volume that the gas spring no longer has to give.
    pub(crate) fn drive(&self, volume: &mut [f64]) {
        for (y, z) in volume.iter_mut().zip(&self.entered) {
            *y -= z;
        }
    }

    /// From the pressures that the springs would carry if nothing entered during this step to those they carry.
    /// `stretch`, where given, loses what entered up to the middle of the step.
    pub(crate) fn let_in(&mut self, k: f64, pressure: &mut [f64], mut stretch: Option<&mut [f64]>) {
        for m in 0..self.leak.len() {
            let half = 0.5 * k * self.leak[m];
            let p = pressure[m] / (1.0 + half * self.stiffness[m]);
            pressure[m] = p;
            if let Some(s) = stretch.as_deref_mut() {
                s[m] -= half * p;
            }
            self.entered[m] += 2.0 * half * p;
            self.taken_j += 2.0 * half * p * p;
        }
    }
}

impl Instrument {
    /// Face the enclosed waves `air` (the index that [`crate::pressure_basis::PressureBasis::attach`] returned) with
    /// this layer or wall. `face_sq` holds `int psi^2 dS` [m^2] of every kept wave over the face, in the waves' own
    /// normalization and order. A second face adds to the first. Returns the decay rate each wave gains [1/s].
    ///
    /// # Errors
    /// Refuses a started instrument, a missing set of waves, integrals that are not one finite number of at least
    /// zero per wave or all zero, a wave that all its faces together damp as fast as it swings, and the card's refusals.
    pub fn attach_absorbing_face(&mut self, air: usize, face: &dyn Absorbs, face_sq: &[f64]) -> Result<Vec<f64>, String> {
        let refuse = |what: &str| Err(format!("absorbing face: {what}"));
        if self.step_index != 0 {
            return refuse("attach it before the first step");
        }
        let Some(waves) = self.air_modes.get(air) else {
            return refuse("no such set of enclosed waves");
        };
        if face_sq.len() != waves.kappa.len() || face_sq.iter().any(|s| !(s.is_finite() && *s >= 0.0)) || face_sq.iter().all(|s| *s == 0.0) {
            return refuse("need one finite integral of at least zero per kept wave, and a face that some wave reaches");
        }
        let k = 1.0 / self.rate;
        let skins_apart = waves.layers.is_some();
        let before = self.absorbing_faces.iter().find(|f| f.air == air);
        let (mut leak, mut rates) = (Vec::with_capacity(face_sq.len()), Vec::with_capacity(face_sq.len()));
        for (m, ((&kappa, &wt2), &sq)) in waves.kappa.iter().zip(&waves.wt2).zip(face_sq).enumerate() {
            let omega = 2.0 / k * (0.5 * k * wt2.sqrt()).asin();
            let g = face.conductance(&self.gas, omega / (2.0 * PI), skins_apart)? * sq;
            let rate = 0.5 * kappa * g;
            let already = before.map_or(0.0, |f| 0.5 * kappa * f.leak[m]);
            if !(already + rate < 0.5 * omega) {
                return refuse("a wave would lose half of itself within a sixth of a period; this first order does not describe such a face");
            }
            leak.push(g);
            rates.push(rate);
        }
        let stiffness = match &waves.layers {
            None => waves.kappa.clone(),
            Some(l) => l.stiffness_within_a_step(),
        };
        if let Some(face) = self.absorbing_faces.iter_mut().find(|f| f.air == air) {
            for (old, new) in face.leak.iter_mut().zip(leak) {
                *old += new;
            }
        } else {
            let entered = vec![0.0; leak.len()];
            self.absorbing_faces.push(AbsorbingFace { air, leak, stiffness, entered, taken_j: 0.0 });
        }
        self.prepared = false;
        Ok(rates)
    }

    /// What the absorbing faces have taken so far [J].
    #[must_use]
    pub fn absorbed_by_faces_j(&self) -> f64 {
        self.absorbing_faces.iter().map(|f| f.taken_j).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cylinder::Cylinder;
    use crate::pressure_basis::{PressureBasis, PressureMode, WallIntegrals};
    use crate::{Body, Cavity};

    const LENGTH: f64 = 1.0;
    const SIDE: f64 = 0.05;

    fn fleece(thickness_m: f64) -> Layer {
        Layer { card: PorousCard::pinta_fleece_foam02(), thickness_m }
    }

    /// An impedance tube: a square duct between two blocks too heavy to move, with one standing wave of `p` half
    /// lengths. Its square is 1 at either end and one half in the mean.
    fn tube(p: usize, walls: bool) -> (Instrument, usize) {
        let mut ins = Instrument::new(48_000.0);
        let mut heads = Vec::new();
        for (z, facing) in [(0.0, -1.0), (LENGTH, 1.0)] {
            let mut block = Body::point("block", 1e9);
            block.h = SIDE;
            block.origin[2] = z;
            block.facing = facing;
            heads.push(ins.add(block));
        }
        let volume = SIDE * SIDE * LENGTH;
        ins.cavities.push(Cavity { heads, volume, port: None });
        let kz = p as f64 * PI / LENGTH;
        let sides = 0.5 * 4.0 * SIDE * LENGTH;
        let basis = PressureBasis {
            volume,
            modes: vec![PressureMode { omega: kz * ins.gas.sound_speed, mean_square: 0.5, shape: 0 }],
            aperture: None,
            walls: walls.then(|| vec![WallIntegrals { volume_sq: 0.5 * volume, surface_sq: sides + 2.0 * SIDE * SIDE, surface_grad: kz * kz * sides }]),
        };
        let slot = basis.attach(&mut ins, 0, |b, _, _| b.h * b.h, |b, _| b.facing).unwrap();
        (ins, slot)
    }

    /// The decay rate [1/s] of the tube's wave, let go from rest, over a whole number of its periods.
    fn ring(ins: &mut Instrument, slot: usize, periods: f64) -> f64 {
        let k = 1.0 / ins.rate;
        ins.air_modes[slot].x[0] = 1e-9;
        ins.air_modes[slot].xp[0] = 1e-9;
        let omega = 2.0 / k * (0.5 * k * ins.air_modes[slot].wt2[0].sqrt()).asin();
        let period = 2.0 * PI / omega * ins.rate;
        // The largest swing within one period, early and late.
        let swing = |ins: &mut Instrument, until: usize, step: &mut usize| {
            let mut most = 0.0f64;
            while *step < until {
                ins.try_step(&mut []).unwrap();
                *step += 1;
                if *step + (period.ceil() as usize) >= until {
                    most = most.max(ins.air_modes[slot].x[0].abs());
                }
            }
            most
        };
        let mut step = 0;
        let (early, late) = ((4.0 * period).round() as usize, ((4.0 + periods) * period).round() as usize);
        let a = swing(ins, early, &mut step);
        let b = swing(ins, late, &mut step);
        (a / b).ln() / ((late - early) as f64 * k)
    }

    /// The same rate for a wave that is gone within a few periods. `x_n^2 - x_(n-1) x_(n+1)` of one damped wave falls
    /// as the square of its swing without swinging itself. It is read over eight periods: some thirty periods on, such a
    /// wave has sunk to 1e-13 of its start, and what is left is the drift of the two free end blocks.
    fn ring_out(ins: &mut Instrument, slot: usize, period_s: f64) -> f64 {
        ins.air_modes[slot].x[0] = 1e-9;
        ins.air_modes[slot].xp[0] = 1e-9;
        let (early, late) = ((4.0 * period_s * ins.rate).round() as usize, (12.0 * period_s * ins.rate).round() as usize);
        let mut fallen = [0.0; 2];
        for step in 1..=late {
            let older = ins.air_modes[slot].xp[0];
            ins.try_step(&mut []).unwrap();
            let (now, before) = (ins.air_modes[slot].x[0], ins.air_modes[slot].xp[0]);
            if step == early || step == late {
                fallen[usize::from(step == late)] = before * before - older * now;
            }
        }
        (fallen[0] / fallen[1]).ln() / (2.0 * (late - early) as f64) * ins.rate
    }

    /// Re artanh(b) by its series, for |b| well below 1.
    fn artanh_re(b: C64) -> f64 {
        let (square, mut term, mut sum) = (b * b, b, 0.0);
        for n in 0..60 {
            sum += term.re / (2 * n + 1) as f64;
            term = term * square;
        }
        sum
    }

    #[test]
    fn g2_a_lined_tube_rings_down_as_its_exact_dispersion_relation_says() {
        // The exact rate follows from tan(k L) = i rho c Y with the layer's own Y at the ringing frequency. Nothing
        // here enters the solve but the card and the thickness.
        for (p, thickness, within) in [(3usize, 0.01, 0.03), (5, 0.005, 0.03), (9, 0.005, 0.04)] {
            let (mut ins, slot) = tube(p, false);
            let layer = fleece(thickness);
            let gas = ins.gas.clone();
            let own = p as f64 * gas.sound_speed / (2.0 * LENGTH);
            let b = layer.admittance(&gas, own).unwrap().scale(gas.density * gas.sound_speed);
            let exact = gas.sound_speed / LENGTH * artanh_re(b);
            let said = ins.attach_absorbing_face(slot, &layer, &[SIDE * SIDE]).unwrap()[0];
            let heard = ring(&mut ins, slot, 300.0);
            assert!((heard / said - 1.0).abs() < 0.01, "wave {p}: {heard} 1/s where {said} were attached");
            assert!((heard / exact - 1.0).abs() < within, "wave {p}, {thickness} m: {heard} 1/s against {exact}");
            // The tube without a layer keeps its sound, so the check above can fail.
            let (mut bare, slot) = tube(p, false);
            assert!(ring(&mut bare, slot, 300.0).abs() < 1e-2 * exact);
        }
    }

    #[test]
    fn g0_the_face_takes_exactly_what_the_wave_loses_and_adds_to_the_wall_layers() {
        let (mut ins, slot) = tube(5, false);
        let layer = fleece(0.03);
        ins.attach_absorbing_face(slot, &layer, &[SIDE * SIDE]).unwrap();
        let start = 0.5 * ins.air_modes[slot].kappa[0] * 1e-18;
        let rate = ring(&mut ins, slot, 200.0);
        let left = (-2.0 * rate * 204.0 / (5.0 * ins.gas.sound_speed / (2.0 * LENGTH))).exp();
        assert!((ins.absorbed_by_faces_j() / (start * (1.0 - left)) - 1.0).abs() < 0.01);

        let (mut skin, slot) = tube(5, true);
        let alone = ring(&mut skin, slot, 60.0);
        let (mut both, slot) = tube(5, true);
        let said = both.attach_absorbing_face(slot, &layer, &[SIDE * SIDE]).unwrap()[0];
        let together = ring(&mut both, slot, 60.0);
        assert!(alone > 0.0 && (together / (alone + said) - 1.0).abs() < 0.01, "{together} against {alone} + {said}");
        // Two faces take what one of twice the integral takes.
        let (mut twice, slot) = tube(5, true);
        twice.attach_absorbing_face(slot, &layer, &[0.5 * SIDE * SIDE]).unwrap();
        twice.attach_absorbing_face(slot, &layer, &[0.5 * SIDE * SIDE]).unwrap();
        assert!((ring(&mut twice, slot, 60.0) / together - 1.0).abs() < 1e-9);
    }

    #[test]
    fn g1_stacked_flat_faces_fill_the_tube() {
        // The square of a wave over all flat faces across a round tube, added up over their height, is its square
        // over the volume. The rule for one face has no such sum in it.
        let shape = Cylinder { radius: 0.22, depth: 0.45 };
        let volume = PI * shape.radius * shape.radius * shape.depth;
        let (x, w) = fs_math::quadrature::gauss_legendre(80);
        for md in shape.modes(343.0, 2000.0).unwrap().iter().step_by(7) {
            // The height runs as the sine of an angle, so that the faces shrink smoothly to nothing at both ends.
            let sum: f64 = x.iter().zip(&w).map(|(x, w)| {
                let angle = 0.5 * PI * x;
                w * 0.5 * PI * shape.radius * angle.cos() * shape.flat_face_sq(md, shape.radius * angle.sin()).unwrap()
            }).sum();
            assert!((sum / (volume * md.lambda) - 1.0).abs() < 1e-9, "{md:?}: {sum}");
        }
        assert!((shape.mean_depth_below(0.0).unwrap() / (0.25 * PI * shape.radius) - 1.0).abs() < 1e-12);
        // Half its radius up, a disc is a third less the triangle: 1/3 - sqrt(3) / (4 pi).
        assert!((shape.share_below(-0.11).unwrap() - (1.0 / 3.0 - 3.0f64.sqrt() / (4.0 * PI))).abs() < 1e-12);
        for level in [-0.22, 0.22, f64::NAN] {
            assert!(shape.mean_depth_below(level).is_err());
        }
    }

    #[test]
    fn g0_a_wall_keeps_the_share_that_a_reverberation_room_would_measure() {
        // The share of a plane wave at the angle t to the normal is 4 z cos t / (1 + z cos t)^2, and a diffuse field
        // weighs it with 2 cos t sin t. The closed form is used to find z; here the integral is done by points.
        let gas = crate::standard_gas();
        let (x, w) = fs_math::quadrature::gauss_legendre(80);
        let over_angles = |share: &dyn Fn(f64) -> f64| -> f64 {
            x.iter().zip(&w).map(|(x, w)| {
                let cos = 0.5 * (x + 1.0);
                0.5 * w * 2.0 * cos * share(cos)
            }).sum()
        };
        for kept in [0.01, 0.06, 0.3, 0.9] {
            let wall = MeasuredWall::new(vec![(500.0, kept)]).unwrap();
            let z = 1.0 / (wall.conductance(&gas, 700.0, false).unwrap() * gas.density * gas.sound_speed);
            let back = over_angles(&|cos| 4.0 * z * cos / (1.0 + z * cos).powi(2));
            assert!((back / kept - 1.0).abs() < 1e-6, "{kept}: {back} at {z}");
        }
        // Pierce's Eq. (10-4.16) for the wave and its reflection at a rigid wall, over the power that arrives.
        let hz = 1000.0;
        let half = PI * hz * gas.density;
        let (viscous, thermal) = ((half * gas.dynamic_viscosity).sqrt(), (half * gas.thermal_conductivity / gas.specific_heat_cp).sqrt());
        let skins = over_angles(&|cos| {
            4.0 * (viscous * (1.0 - cos * cos) + (gas.gamma - 1.0) * thermal) / (gas.density * gas.sound_speed * cos)
        });
        assert!((skins_share(&gas, hz) / skins - 1.0).abs() < 1e-9 && skins > 1e-3 && skins < 2e-2, "{skins}");
        let bare = MeasuredWall::new(vec![(hz, skins)]).unwrap();
        assert!(bare.conductance(&gas, hz, true).unwrap() < 1e-9 * bare.conductance(&gas, hz, false).unwrap());
        // Straight over the logarithm of the frequency, and level past the ends.
        let wall = MeasuredWall::new(vec![(250.0, 0.1), (1000.0, 0.3)]).unwrap();
        for (hz, share) in [(20.0, 0.1), (250.0, 0.1), (500.0, 0.2), (1000.0, 0.3), (9000.0, 0.3)] {
            assert!((wall.share(hz) - share).abs() < 1e-12, "{hz}");
        }
        for wrong in [vec![], vec![(0.0, 0.1)], vec![(500.0, 0.1), (500.0, 0.2)], vec![(500.0, 0.96)], vec![(500.0, -0.1)], vec![(500.0, f64::NAN)]] {
            assert!(MeasuredWall::new(wrong.clone()).is_err(), "{wrong:?}");
        }
        assert!(wall.conductance(&gas, 0.0, false).is_err());
    }

    #[test]
    fn g2_a_duct_of_hard_walls_rings_down_as_its_exact_dispersion_relation_says() {
        // Four walls of the admittance Y: k_x tan(k_x a / 2) = i omega rho Y in either direction across, and
        // omega^2 = c^2 (k_z^2 + 2 k_x^2). The series of x tan x = q is x^2 = q - q^2/3 + 4 q^3/45.
        for (p, kept) in [(5usize, 0.06), (5, 0.3), (9, 0.6)] {
            let (mut ins, slot) = tube(p, false);
            let gas = ins.gas.clone();
            let wall = MeasuredWall::new(vec![(1000.0, kept)]).unwrap();
            let beta = wall.conductance(&gas, 1000.0, false).unwrap() * gas.density * gas.sound_speed;
            let kz = p as f64 * PI / LENGTH;
            let mut omega = C64::from_re(gas.sound_speed * kz);
            for _ in 0..100 {
                let q = C64::new(0.0, 0.5 * beta * SIDE / gas.sound_speed) * omega;
                let across = q - (q * q).scale(1.0 / 3.0) + (q * q * q).scale(4.0 / 45.0);
                let squared = C64::from_re(kz * kz) + across.scale(2.0 * (2.0 / SIDE).powi(2));
                omega = squared.scale(gas.sound_speed * gas.sound_speed).sqrt();
            }
            let said = ins.attach_absorbing_face(slot, &wall, &[0.5 * 4.0 * SIDE * LENGTH]).unwrap()[0];
            let heard = ring_out(&mut ins, slot, 2.0 * LENGTH / (p as f64 * gas.sound_speed));
            assert!((heard / said - 1.0).abs() < 0.01, "wave {p}: {heard} 1/s where {said} were attached");
            assert!((heard / omega.im - 1.0).abs() < 0.02, "wave {p}, {kept}: {heard} 1/s against {}", omega.im);
        }
    }

    #[test]
    fn g2_the_waves_of_a_round_room_fall_on_average_as_sabine_says() {
        // A round stairwell, 3 m across and 4 m high, plastered all over. Sabine: the energy falls at c kept S / 4 V,
        // which knows nothing of any wave. Its waves reach that rate from below as they grow shorter; the same mean
        // worked out apart from this code is 0.9165 of it from 300 to 500 Hz and 0.9493 from 500 to 700 Hz.
        let gas = crate::standard_gas();
        let (room, c) = (Cylinder { radius: 1.5, depth: 4.0 }, gas.sound_speed);
        let volume = PI * room.radius * room.radius * room.depth;
        let surface = 2.0 * PI * room.radius * (room.depth + room.radius);
        let kept = 0.02;
        let wall = MeasuredWall::new(vec![(500.0, kept)]).unwrap();
        let waves = room.modes(c, 700.0).unwrap();
        for (from, to, share) in [(300.0, 500.0, 0.9165), (500.0, 700.0, 0.9493)] {
            let rates: Vec<f64> = waves.iter().filter(|md| (from..to).contains(&(md.omega / (2.0 * PI)))).map(|md| {
                let round = room.round_wall_sq(md, -room.radius).unwrap();
                // One flat end: J_m^2 over the disc, from the volume's own integral.
                let end = volume * md.lambda / if md.p == 0 { room.depth } else { 0.5 * room.depth };
                let g = wall.conductance(&gas, md.omega / (2.0 * PI), false).unwrap() * (round + 2.0 * end);
                gas.density * c * c / (volume * md.lambda) * g
            }).collect();
            let mean = rates.iter().sum::<f64>() / rates.len() as f64;
            let sabine = c * kept * surface / (4.0 * volume);
            // A wall that keeps this little is 2 % softer than 8 / share says.
            assert!((mean / sabine / share - 1.0).abs() < 0.03, "{from} to {to} Hz: {} of Sabine's rate over {} waves", mean / sabine, rates.len());
        }
    }

    #[test]
    fn g1_the_round_wall_above_a_height_adds_up_to_the_whole() {
        let shape = Cylinder { radius: 0.22, depth: 0.45 };
        let (x, w) = fs_math::quadrature::gauss_legendre(120);
        for md in shape.modes(343.0, 2000.0).unwrap().iter().step_by(7) {
            for level in [-0.22, -0.11, 0.0, 0.17] {
                let from = (level / shape.radius).asin();
                let half = 0.5 * PI - from;
                let around: f64 = x.iter().zip(&w).map(|(x, w)| {
                    let turn = md.m as f64 * (0.5 * PI + half * x);
                    w * half * shape.radius * if md.m == 0 { 1.0 } else if md.sine { turn.sin().powi(2) } else { turn.cos().powi(2) }
                }).sum();
                let along = if md.p == 0 { shape.depth } else { 0.5 * shape.depth };
                let straight = crate::radiation::bessel_j(md.m, md.alpha).powi(2) * around * along;
                let got = shape.round_wall_sq(md, level).unwrap();
                assert!((got - straight).abs() < 1e-9 * shape.radius * along, "{md:?} above {level}: {got} against {straight}");
            }
        }
        let md = shape.modes(343.0, 2000.0).unwrap()[3];
        for level in [-0.23, 0.221, f64::NAN] {
            assert!(shape.round_wall_sq(&md, level).is_err());
        }
    }

    #[test]
    fn g0_a_face_that_cannot_be_is_refused_and_leaves_the_gas_alone() {
        let (mut ins, slot) = tube(3, false);
        let layer = fleece(0.02);
        assert!(ins.attach_absorbing_face(slot + 1, &layer, &[1e-3]).unwrap_err().contains("no such set"));
        for bad in [&[][..], &[-1.0], &[f64::NAN], &[0.0], &[1e-3, 1e-3]] {
            assert!(ins.attach_absorbing_face(slot, &layer, bad).unwrap_err().contains("one finite integral"));
        }
        assert!(ins.attach_absorbing_face(slot, &fleece(0.0), &[1e-3]).is_err());
        assert!(ins.attach_absorbing_face(slot, &fleece(0.1), &[10.0]).unwrap_err().contains("first order"));
        assert!(ins.absorbing_faces.is_empty());
        // Two faces that each could be, and together damp the wave faster than either may.
        let wall = MeasuredWall::new(vec![(500.0, 0.3)]).unwrap();
        let (mut both, slot) = tube(3, false);
        let omega = 3.0 * PI * both.gas.sound_speed / LENGTH;
        let area = 0.3 * omega / (0.5 * both.air_modes[slot].kappa[0] * wall.conductance(&both.gas, 500.0, false).unwrap());
        assert!((both.attach_absorbing_face(slot, &wall, &[area]).unwrap()[0] / (0.3 * omega) - 1.0).abs() < 1e-3);
        assert!(both.attach_absorbing_face(slot, &wall, &[area]).unwrap_err().contains("first order"));
        ins.try_step(&mut []).unwrap();
        assert!(ins.attach_absorbing_face(slot, &layer, &[1e-3]).unwrap_err().contains("before the first step"));
    }
}
