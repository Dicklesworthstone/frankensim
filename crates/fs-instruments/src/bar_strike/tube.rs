//! A closed-open tube under the bar, coupled both ways. The air column's odd plane-wave modes are oscillators
//! on the mouth's volume displacement; each hears the bar through the bar's own Burton-Miller field averaged
//! over the mouth, and by reciprocity the same number is the force of the mouth's flow on each bar mode, so
//! the coupling has no constant of its own.
//!
//! The tube's own frequency and loss are Doutaut, Matignon and Chaigne, JASA 104 (1998): Eq. 7 for the
//! viscothermal wall, Eq. 12 (Levine and Schwinger, unflanged) for the open end. The rigid bar's reflection of
//! the mouth's flow back onto the mouth is solved by the same BEM, which is what lowers a tube close under a bar.
//!
//! With the card's `tube_bore_m` row the bore is the one drawn, and each mode is the same fixed point with the column's
//! length replaced by its plane-wave length in the mouth's units: a walk up the bore, each cylinder's phase at its own
//! Eq. 7 speed, and at each change of radius the pressure and the volume velocity continuous. The open end's correction
//! is Eq. 12's at the mouth, as above. Each mode's mass per unit volume velocity, its wall loss (Eq. 7's viscous term on
//! the mode's kinetic energy, its thermal term on the potential energy, each cylinder at its own radius) and its open-end
//! loss come from the mode's energy along the bore. Drawn as one cylinder, the bore gives the law above bit for bit.
//! Declared omissions of the drawn bore: at a change of radius only the plane wave is carried, so the inertance of the
//! step's evanescent field and the loss on the step's annular face are left out; sloped pieces are cylinders
//! `BORE_CUT_M` long.
//!
//! Declared omissions, none corrected by a constant: the tube's wall is not a scatterer of the bar's field; the
//! mouth radiates to the receiver as a free compact source, with no reflection off the bar; the mouth's flow is a
//! piston; each tube mode's reflection is taken at that mode's frequency and modes aren't coupled through it; the
//! neighbouring bars and the frame are absent.
//!
//! Without the card's observer row the receiver hears the bar itself through the narrow-band law, as a bar alone
//! does. With it, the broadband observer hears the bar: its one-way copy of the bar steps under the same held
//! forces the bar takes, the contact and the tube's reaction on each mode, so it hears the coupled bar and moves
//! nothing, and the mouth's term is added to it as it is to the narrow-band one.
//!
//! Each bar mode exchanges with its nearest tube mode alone, resistance and inertance alike. A transfer held at
//! one tube mode's frequency is only true near that frequency, and with every pair kept A3's tube modes at 2027
//! and 2500 Hz against the bar's 220 Hz mode broke passivity. This rule was chosen after seeing that refusal. A
//! broadband fit per pair is the real cure and hasn't been done.
use crate::bar_strike::bar::TAU;
use crate::bar_strike::card::{Card, Tube};
use crate::bar_strike::render::{Body, strike_budget};
use fs_aeroac::room::aperture::{RadiationSpace, VolumeReceiver};
use fs_couple::modal_acoustic_time::broadband::{
    BroadbandModalObserver, MAX_MODAL_OBSERVER_DELAY_SAMPLES,
};
use fs_couple::modal_acoustic_time::{
    ModalAcousticMode, ModalAcousticTimeModel, ModalAcousticWorkspace,
};
pub use fs_duct::closed_open::IsolatedMode;
#[cfg(test)]
pub use fs_duct::closed_open::open_end;
use fs_duct::closed_open::{self as duct_column, ClosedOpenColumn};
use fs_material::gas::GasState;
use fs_math::c64::C64;
use fs_math::det;
use fs_modal::time::linear_step::HeldMode;
use fs_phs::mechanical::{LinearLoad, MutualLoad, PortMotion};

fn column_of(tube: &Tube) -> Result<ClosedOpenColumn, String> {
    ClosedOpenColumn::new(
        tube.radius_m,
        tube.air_length_m,
        tube.modes,
        tube.bore.clone(),
    )
    .map_err(|e| e.to_string())
}

/// The column's first `tube.modes` odd modes via the owning `fs_duct::closed_open` law
/// (Doutaut, Matignon & Chaigne Eq. 7 wall loss + Eq. 12 Levine-Schwinger open end).
pub fn isolated_modes(tube: &Tube, gas: &GasState) -> Result<Vec<IsolatedMode>, String> {
    let col = column_of(tube)?;
    duct_column::isolated_modes(&col, gas).map_err(|e| e.to_string())
}

/// The drawn bore as cylinders from the floor face up, `[length, radius]` [m], delegated to
/// `fs_duct::closed_open::cylinders`.
pub fn cylinders(tube: &Tube) -> Vec<[f64; 2]> {
    let col = column_of(tube).expect("valid closed-open tube geometry");
    duct_column::cylinders(&col)
}

/// A mode's acoustic mass per unit mouth volume velocity [kg/m^4]: `rho L / (2 S)`, delegated to
/// `fs_duct::closed_open::acoustic_mass`.
pub fn acoustic_mass(gas: &GasState, tube: &Tube, mode: &IsolatedMode) -> f64 {
    let col = column_of(tube).expect("valid closed-open tube geometry");
    duct_column::acoustic_mass(gas, &col, mode)
}

/// The mouth's centre: under the bar's middle, mid-width, `gap_m` below the plane of the uncut lower face.
pub fn mouth_centre(card: &Card, tube: &Tube) -> [f64; 3] {
    [
        0.5 * card.length_m,
        0.0,
        -0.5 * card.thickness_m - tube.gap_m,
    ]
}

/// Nineteen equal-area points across the mouth: 1, then rings of 6 and 12.
pub fn mouth_points(centre: [f64; 3], radius: f64) -> Vec<[f64; 3]> {
    let ring = |n: usize, r: f64, start: f64| -> Vec<[f64; 3]> {
        (0..n)
            .map(|i| {
                let t = start + TAU * i as f64 / n as f64;
                [
                    centre[0] + r * det::cos(t),
                    centre[1] + r * det::sin(t),
                    centre[2],
                ]
            })
            .collect()
    };
    let mut points = vec![centre];
    points.extend(ring(6, radius * (4.0_f64 / 19.0).sqrt(), 0.0));
    points.extend(ring(12, radius * (13.0_f64 / 19.0).sqrt(), TAU / 24.0));
    points
}

/// The numbers the BEM gives one tube mode at that mode's frequency, exp(-iwt).
#[derive(Clone, Debug, PartialEq)]
pub struct MouthField {
    /// Mouth-mean pressure per unit modal velocity of each bar mode.
    pub per_bar_mode: Vec<C64>,
    /// Mouth-mean pressure reflected by the rigid bar per unit outward mouth volume velocity [kg/(m^4 s)].
    pub reflection: C64,
}

/// Project a mass-normalized coordinate onto the physical volume at the mouth.
struct MouthMode {
    motion: HeldMode,
    #[cfg(test)]
    omega: f64,
    decay: f64,
    /// 1 / sqrt(acoustic mass including the bar's reflection).
    inverse_root_mass: f64,
}

impl MouthMode {
    fn new(omega: f64, decay: f64, inverse_root_mass: f64, h: f64) -> Result<Self, String> {
        if !(decay > 0.0 && decay < omega) {
            return Err(format!(
                "tube mode at {:.2} Hz has decay {decay:.3} /s: it needs positive and underdamped",
                omega / TAU
            ));
        }
        if !(inverse_root_mass.is_finite() && inverse_root_mass > 0.) {
            return Err("invalid mouth volume projection".into());
        }
        Ok(Self {
            motion: HeldMode::new(omega, 2. * decay, h).ok_or("invalid tube mode or step")?,
            #[cfg(test)]
            omega,
            decay,
            inverse_root_mass,
        })
    }
}

/// What a card's tube becomes: the tube modes with the bar's reflection in them and the coupling to each bar mode.
#[derive(Clone, Debug, PartialEq)]
pub struct Network {
    /// omega [rad/s], decay [1/s], 1/sqrt(mass) per tube mode.
    pub tube: Vec<[f64; 3]>,
    /// Velocity coupling (mutual resistance) per tube mode, then per bar mode.
    pub resistance: Vec<Vec<f64>>,
    /// Acceleration coupling (mutual inertance), dimensionless, same shape.
    pub inertance: Vec<Vec<f64>>,
}

impl Network {
    /// Build from the isolated modes and the BEM fields. `bar_omega` are the bar's elastic modes [rad/s]; each keeps
    /// its coupling to the tube mode nearest it, with the bar's reflection in, and to no other. See the header.
    pub fn new(
        gas: &GasState,
        tube: &Tube,
        modes: &[IsolatedMode],
        fields: &[MouthField],
        bar_omega: &[f64],
    ) -> Result<Network, String> {
        let column = column_of(tube)?;
        if modes.len() != tube.modes || fields.len() != modes.len() {
            return Err("the tube, isolated modes and mouth fields disagree on mode count".into());
        }
        if !bar_omega.iter().all(|&w| w.is_finite() && w > 0.) {
            return Err("invalid elastic mode frequency".into());
        }
        let mut out = Network {
            tube: Vec::with_capacity(modes.len()),
            resistance: Vec::with_capacity(modes.len()),
            inertance: Vec::with_capacity(modes.len()),
        };
        for (mode, field) in modes.iter().zip(fields) {
            let w0 = mode.omega_rad_s;
            let mass0 = duct_column::acoustic_mass(gas, &column, mode);
            if !(w0.is_finite() && w0 > 0. && mass0.is_finite() && mass0 > 0.)
                || field
                    .per_bar_mode
                    .iter()
                    .any(|z| !z.re.is_finite() || !z.im.is_finite())
            {
                return Err("invalid isolated mode or nonfinite mouth transfer".into());
            }
            // exp(-iwt): i dU/dt-free reactance X in p = R U + X dU/dt is -Im(Z)/w.
            let mass = mass0 - field.reflection.im / w0;
            if !(mass.is_finite() && mass > 0.0) {
                return Err("the bar's reflection leaves a tube mode no mass".into());
            }
            let w = w0 * (mass0 / mass).sqrt();
            let decay = ((mode.wall_per_s + mode.radiation_per_s) * 2.0 * mass0
                + field.reflection.re)
                / (2.0 * mass);
            let root = mass.sqrt();
            if !(w.is_finite() && w > 0. && decay.is_finite()) {
                return Err("unrepresentable loaded tube mode".into());
            }
            out.tube.push([w, decay, 1.0 / root]);
            out.resistance
                .push(field.per_bar_mode.iter().map(|g| g.re / root).collect());
            out.inertance.push(
                field
                    .per_bar_mode
                    .iter()
                    .map(|g| -g.im / (w0 * root))
                    .collect(),
            );
        }
        if out
            .resistance
            .iter()
            .any(|row| row.len() != bar_omega.len())
        {
            return Err(
                "the mouth fields and the bar modes disagree on how many bar modes there are"
                    .into(),
            );
        }
        let nearest: Vec<Option<usize>> = bar_omega
            .iter()
            .map(|&w| {
                (0..out.tube.len()).min_by(|&a, &b| {
                    (out.tube[a][0] - w)
                        .abs()
                        .total_cmp(&(out.tube[b][0] - w).abs())
                })
            })
            .collect();
        for (m, (r, x)) in out
            .resistance
            .iter_mut()
            .zip(&mut out.inertance)
            .enumerate()
        {
            for (k, kept) in nearest.iter().enumerate() {
                if *kept != Some(m) {
                    r[k] = 0.0;
                    x[k] = 0.0;
                }
            }
        }
        Ok(out)
    }
}

/// The bar over its tube: the bar's existing modal body, the tube modes beside it, and the coupling between them
/// held for one substep from the states at its start.
pub struct TubeBody {
    body: ModalAcousticTimeModel,
    workspace: ModalAcousticWorkspace,
    tube: Vec<MouthMode>,
    load: MutualLoad,
    bar_omega: Vec<f64>,
    bar_decay: Vec<f64>,
    bar_held: Vec<f64>,
    total: Vec<f64>,
    tube_force: Vec<f64>,
    bar_motion: Vec<PortMotion>,
    tube_motion: Vec<PortMotion>,
    bar_pressure: f64,
    /// Absent in mechanical tests that have no pressure observation.
    receiver: Option<VolumeReceiver>,
    /// The broadband observer, when the card names one: it hears the bar in place of the narrow-band law.
    observer: Option<BroadbandModalObserver>,
    /// The observer's pressure after the substeps just taken [Pa].
    observed: f64,
    /// The narrow-band receiver plus the mouth, kept apart when the observer is the one heard.
    narrow: Vec<f64>,
}

impl TubeBody {
    /// `bar` are the bar's modal oscillators (`elastic` band modes, then rigid coordinates). Refuses a
    /// coupling that isn't passive at this loss: mass and velocity matrices must both be positive definite.
    pub fn new(
        rate_hz: u32,
        bar: &[ModalAcousticMode],
        elastic: usize,
        network: &Network,
        receiver: Option<VolumeReceiver>,
    ) -> Result<TubeBody, String> {
        if elastic > bar.len() {
            return Err("elastic mode count exceeds the bar mode count".into());
        }
        let h = 1.0 / f64::from(rate_hz);
        let body = ModalAcousticTimeModel::try_new_with_free_coordinates(
            rate_hz,
            bar.to_vec(),
            strike_budget(),
        )
        .map_err(|e| format!("modal body: {e:?}"))?;
        let workspace = ModalAcousticWorkspace::new(&body);
        let bar_omega: Vec<f64> = bar[..elastic]
            .iter()
            .map(|m| m.angular_frequency_rad_s)
            .collect();
        let bar_decay: Vec<f64> = bar[..elastic]
            .iter()
            .map(|m| m.damping_ratio * m.angular_frequency_rad_s)
            .collect();
        let tube: Vec<MouthMode> = network
            .tube
            .iter()
            .map(|t| MouthMode::new(t[0], t[1], t[2], h))
            .collect::<Result<_, _>>()?;
        let (t, n) = (tube.len(), elastic);
        let diagonal = |decay: f64| LinearLoad {
            inertance: 1.,
            resistance: 2. * decay,
        };
        let load = MutualLoad::prepare(
            &bar_decay.iter().copied().map(diagonal).collect::<Vec<_>>(),
            &tube
                .iter()
                .map(|mode| diagonal(mode.decay))
                .collect::<Vec<_>>(),
            &network.inertance,
            &network.resistance,
        )
        .map_err(|e| format!("tube coupling refused: {e}"))?;
        Ok(TubeBody {
            body,
            workspace,
            tube_force: vec![0.0; t],
            tube_motion: vec![PortMotion::default(); t],
            tube,
            load,
            bar_omega,
            bar_decay,
            bar_held: vec![0.0; n],
            total: vec![0.0; bar.len()],
            bar_motion: vec![PortMotion::default(); n],
            bar_pressure: 0.0,
            receiver,
            observer: None,
            observed: 0.0,
            narrow: Vec::new(),
        })
    }

    /// The bar's own modal model, built as a bar alone builds it: the broadband observer is fitted on it.
    pub fn model(&self) -> &ModalAcousticTimeModel {
        &self.body
    }

    /// Hear the bar through `observer` in place of the narrow-band law. The narrow-band receiver, plus the
    /// mouth, is still computed and kept apart as the check that the bar and the tube did not change.
    pub fn observe(&mut self, observer: BroadbandModalObserver) {
        self.observer = Some(observer);
    }

    /// Mechanical energy: both sets of modes plus the mutual kinetic term.
    #[cfg(test)]
    pub fn energy(&self) -> f64 {
        let states = self.body.states();
        let mut e = 0.0;
        for (k, w) in self.bar_omega.iter().enumerate() {
            let s = &states[k];
            e += 0.5 * s.velocity_m_sqrt_kg_per_s * s.velocity_m_sqrt_kg_per_s;
            e += 0.5 * w * w * s.displacement_m_sqrt_kg * s.displacement_m_sqrt_kg;
        }
        for (row, o) in self.load.rows().zip(&self.tube) {
            let v = o.motion.velocity();
            let q = o.motion.displacement();
            e += 0.5 * v * v;
            e += 0.5 * o.omega * o.omega * q * q;
            for (k, z) in row.iter().enumerate() {
                e += z.inertance * states[k].velocity_m_sqrt_kg_per_s * v;
            }
        }
        e
    }

    /// Power lost to the two loss laws and the mutual resistance at this instant [W per unit modal mass].
    #[cfg(test)]
    pub fn dissipation(&self) -> f64 {
        let states = self.body.states();
        let mut p = 0.0;
        for (k, a) in self.bar_decay.iter().enumerate() {
            let v = states[k].velocity_m_sqrt_kg_per_s;
            p += 2.0 * a * v * v;
        }
        for (row, o) in self.load.rows().zip(&self.tube) {
            let v = o.motion.velocity();
            p += 2.0 * o.decay * v * v;
            for (k, z) in row.iter().enumerate() {
                p += 2.0 * z.resistance * states[k].velocity_m_sqrt_kg_per_s * v;
            }
        }
        p
    }

    /// The tube modes' velocities, for a test.
    #[cfg(test)]
    pub fn tube_velocities(&self) -> Vec<f64> {
        self.tube.iter().map(|o| o.motion.velocity()).collect()
    }

    /// The bar modes' velocities, for a test.
    #[cfg(test)]
    pub fn bar_velocities(&self) -> Vec<f64> {
        self.body
            .states()
            .iter()
            .take(self.bar_omega.len())
            .map(|s| s.velocity_m_sqrt_kg_per_s)
            .collect()
    }
}

impl Body for TubeBody {
    fn strike_displacement(&self, projection: &[f64]) -> f64 {
        self.body
            .states()
            .iter()
            .zip(projection)
            .map(|(s, p)| s.displacement_m_sqrt_kg * p)
            .sum()
    }

    fn step(&mut self, forces: &[f64]) -> Result<(), String> {
        if forces.len() != self.total.len() {
            return Err("force and bar mode counts disagree".into());
        }
        {
            let states = self.body.states();
            for (k, motion) in self.bar_motion.iter_mut().enumerate() {
                let (w, s) = (self.bar_omega[k], &states[k]);
                motion.velocity = s.velocity_m_sqrt_kg_per_s;
                motion.acceleration = self.bar_held[k]
                    - 2.0 * self.bar_decay[k] * s.velocity_m_sqrt_kg_per_s
                    - w * w * s.displacement_m_sqrt_kg;
            }
            for (motion, o) in self.tube_motion.iter_mut().zip(&self.tube) {
                motion.velocity = o.motion.velocity();
                motion.acceleration = o.motion.acceleration();
            }
        }
        self.total.copy_from_slice(forces);
        self.tube_force.fill(0.);
        self.load
            .add_reactions(
                &self.bar_motion,
                &self.tube_motion,
                &mut self.total[..self.bar_motion.len()],
                &mut self.tube_force,
            )
            .map_err(|e| format!("tube reaction: {e}"))?;
        let frame = self
            .body
            .step_into(&self.total, &mut self.workspace)
            .map_err(|e| format!("modal step: {e:?}"))?;
        self.bar_pressure = frame.observer_pressure_pa;
        if let Some(o) = self.observer.as_mut() {
            // The same held forces the bar just took: the contact and the tube's reaction on each mode.
            self.observed = o
                .step(&self.total)
                .map_err(|e| format!("broadband observer step: {e:?}"))?;
        }
        let n = self.bar_held.len();
        self.bar_held.copy_from_slice(&self.total[..n]);
        for (o, f) in self.tube.iter_mut().zip(&self.tube_force) {
            o.motion.step(*f).ok_or("nonfinite tube motion")?;
        }
        Ok(())
    }

    fn sample(&mut self) -> Result<f64, &'static str> {
        let volume_acceleration: f64 = self
            .tube
            .iter()
            .map(|o| o.motion.acceleration() * o.inverse_root_mass)
            .sum();
        let mouth = match &mut self.receiver {
            Some(receiver) => receiver.step(volume_acceleration)?,
            None => 0.0,
        };
        let narrow = self.bar_pressure + mouth;
        if !narrow.is_finite() {
            return Err("nonfinite narrow pressure");
        }
        if self.observer.is_none() {
            return Ok(narrow);
        }
        self.narrow.push(narrow);
        Ok(self.observed + mouth)
    }

    fn take_narrow(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.narrow)
    }
}

/// Observe the unflanged mouth on the output clock, after mechanical substeps.
pub fn monopole_to_receiver(
    card: &Card,
    tube: &Tube,
    gas: &GasState,
) -> Result<VolumeReceiver, &'static str> {
    let mouth = mouth_centre(card, tube);
    VolumeReceiver::prepare(
        RadiationSpace::Free,
        gas.density,
        gas.sound_speed,
        card.rate_hz,
        core::array::from_fn(|c| card.receiver_m[c] - mouth[c]),
        MAX_MODAL_OBSERVER_DELAY_SAMPLES,
    )
}

/// One JSON row: the isolated column, then what the bar's reflection and field make of it.
pub fn report(
    card: &Card,
    tube: &Tube,
    modes: &[IsolatedMode],
    fields: &[MouthField],
    network: &Network,
) {
    let hz: Vec<f64> = modes.iter().map(|m| m.omega_rad_s / TAU).collect();
    let coupled: Vec<f64> = network.tube.iter().map(|t| t[0] / TAU).collect();
    let decay: Vec<f64> = network.tube.iter().map(|t| t[1]).collect();
    let wall: Vec<f64> = modes.iter().map(|m| m.wall_per_s).collect();
    let open: Vec<f64> = modes.iter().map(|m| m.radiation_per_s).collect();
    let ka: Vec<f64> = modes.iter().map(|m| m.ka).collect();
    let reflection: Vec<[f64; 2]> = fields
        .iter()
        .map(|f| [f.reflection.re, f.reflection.im])
        .collect();
    // Only a drawn bore adds to the row, so a card without one writes the row it always wrote.
    let bore = tube.bore.as_ref().map_or(String::new(), |b| {
        format!(
            ",\"bore_m\":{b:?},\"bore_cylinders\":{},\"acoustic_length_m\":{:?}",
            cylinders(tube).len(),
            modes
                .iter()
                .map(|m| m.acoustic_length_m)
                .collect::<Vec<_>>()
        )
    });
    println!(
        "{{\"suite\":\"bar-strike\",\"case\":\"tube\",\"bar\":\"{}\",\"radius_m\":{},\"air_length_m\":{},\"gap_m\":{},\"mouth_m\":{:?},\"isolated_hz\":{hz:?},\"with_bar_reflection_hz\":{coupled:?},\"decay_per_s\":{decay:?},\"wall_per_s\":{wall:?},\"open_end_per_s\":{open:?},\"ka\":{ka:?},\"reflection_re_im\":{reflection:?},\"resistance\":{:?},\"inertance\":{:?}{bore}}}",
        card.name,
        tube.radius_m,
        tube.air_length_m,
        tube.gap_m,
        mouth_centre(card, tube),
        network.resistance,
        network.inertance,
    );
}
