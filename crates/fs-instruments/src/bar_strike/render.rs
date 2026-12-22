//! The strike: a point-mass mallet with a cited power-law contact on the bar's modal body, heard through
//! the per-mode receiver transfers. Mirrors the bar_s1 test's `render_stroke` on card data. The body is
//! either the bar alone ([`DirectBody`]) or the bar over a Helmholtz resonator (`resonator::CavityBody`);
//! both run the same mallet loop.
use crate::bar_strike::bar::{TAU, hz};
use crate::bar_strike::card::Card;
use fs_couple::modal_acoustic_time::broadband::BroadbandModalObserver;
use fs_couple::modal_acoustic_time::{
    ModalAcousticMode, ModalAcousticTimeBudget, ModalAcousticTimeModel, ModalAcousticWorkspace,
};
use fs_material::visco::{ModalLossFactor, RayleighDamping};
use fs_math::c64::C64;
use fs_modal::ModePair;
use fs_modal::time::ports::ModalPort;

/// One finite scalar. Check dimensions of the quantities used by this route.
pub fn scalar(text: &str, property: &str) -> Result<f64, String> {
    optional_scalar(text, property)?
        .ok_or_else(|| format!("required source property missing: {property}"))
}

fn optional_scalar(text: &str, property: &str) -> Result<Option<f64>, String> {
    let expected = match property {
        "mallet_equivalent_mass" => Some("kg"),
        "fluid_damping_gamma_b" => Some("1/s"),
        // Some packs use this same name for viscosity [Pa s].
        "viscoelastic_constant_eta" => Some("s"),
        "loss_factor" => Some("1"),
        _ => None,
    };
    let mut value = None;
    for line in text.lines() {
        let mut fields = line.split('\t');
        if fields.next() != Some("scalar") || fields.nth(2) != Some(property) {
            continue;
        }
        if value.is_some() {
            return Err(format!("duplicate source property {property}"));
        }
        let x = fields.next().and_then(|s| s.parse::<f64>().ok());
        if let Some(unit) = expected
            && fields.next() != Some(unit)
        {
            return Err(format!("source property {property} needs unit {unit}"));
        }
        value = Some(
            x.filter(|v| v.is_finite())
                .ok_or_else(|| format!("source property {property} is not a finite number"))?,
        );
    }
    Ok(value)
}

/// Amplitude-decay law 1/tau = a0 + a1 f + a2 f^2 as a modal damping ratio (Chaigne and Doutaut 1997,
/// Eqs. 18-19: a0 = gamma_B / 2, a2 = 2 pi^2 eta). The optional scalar `loss_factor`, a loss factor
/// eta_h constant in frequency (a printed whole-bar value), adds a1 = pi eta_h; absent, the law is the
/// two-term one, evaluated exactly as before the row existed. `None` when the card declares no loss.
pub struct Loss {
    rayleigh: RayleighDamping,
    structural: ModalLossFactor,
    /// Every `observation` row of the loss file has an id ending in `-vacuum`: the value was measured with
    /// the air pumped out and holds no air share. Only such a loss pairs with `bar_self_radiation on`.
    pub in_vacuum: bool,
}

impl Loss {
    pub fn read(text: &str) -> Result<Loss, String> {
        let eta = match optional_scalar(text, "loss_factor")? {
            None => 0.,
            Some(eta) if eta > 0.0 && eta <= 0.1 => eta,
            Some(eta) => return Err(format!("loss_factor {eta} must lie in (0, 0.1]")),
        };
        let observations: Vec<&str> = text
            .lines()
            .filter_map(|line| line.strip_prefix("observation\t"))
            .map(|rest| rest.split('\t').next().unwrap_or(""))
            .collect();
        Ok(Loss {
            rayleigh: RayleighDamping::new(
                scalar(text, "fluid_damping_gamma_b")?,
                scalar(text, "viscoelastic_constant_eta")?,
            )
            .map_err(|e| e.to_string())?,
            structural: ModalLossFactor::from_energy_share(eta, 1.).map_err(|e| e.to_string())?,
            in_vacuum: !observations.is_empty()
                && observations.iter().all(|id| id.ends_with("-vacuum")),
        })
    }

    pub fn ratio(&self, f_hz: f64) -> f64 {
        self.rayleigh.modal_zeta_hz(f_hz, self.structural)
    }
}

pub use fs_dcontact::impact::PowerImpactor as Mallet;

/// Force along the strike direction, held for one solver step starting at step zero.
/// After the last entry the load is exactly zero. No resampling or peak matching.
pub struct ForceHistory {
    pub step_hz: u32,
    pub force_n: Vec<f64>,
}

fn step_rate(card: &Card) -> Result<u32, String> {
    card.rate_hz
        .checked_mul(card.substeps)
        .filter(|&rate| rate > 0)
        .ok_or_else(|| "rate_hz times substeps must fit a positive u32".into())
}

impl ForceHistory {
    pub fn parse(text: &str, card: &Card) -> Result<Self, String> {
        let mut lines = text.lines();
        let step_hz = lines
            .next()
            .and_then(|s| s.strip_prefix("step_hz\t"))
            .and_then(|v| v.parse().ok())
            .ok_or("expected step_hz and the solver rate in Hz")?;
        if lines.next() != Some("step\tforce_n") {
            return Err("expected step and force_n columns".into());
        }
        let mut force_n = Vec::new();
        for (step, row) in lines.enumerate() {
            let value = row
                .split_once('\t')
                .filter(|(i, _)| i.parse::<usize>().ok() == Some(step))
                .and_then(|(_, f)| f.parse::<f64>().ok())
                .ok_or_else(|| format!("expected step {step} and force in N"))?;
            force_n.push(value);
        }
        let history = Self { step_hz, force_n };
        history.validate(card)?;
        Ok(history)
    }

    fn validate(&self, card: &Card) -> Result<(), String> {
        let rate = step_rate(card)?;
        if self.step_hz != rate {
            return Err(format!(
                "force history needs {rate} Hz, got {} Hz",
                self.step_hz
            ));
        }
        let frames = (card.duration_s * f64::from(card.rate_hz)).round() as usize;
        if self.force_n.is_empty()
            || self.force_n.len() > frames.saturating_mul(card.substeps as usize)
        {
            return Err("force history must contain at least one step and fit the render".into());
        }
        if let Some(i) = self.force_n.iter().position(|f| !f.is_finite() || *f < 0.0) {
            return Err(format!(
                "expected a finite compressive force in N at step {i}"
            ));
        }
        Ok(())
    }

    pub fn write(&self, mut out: impl std::io::Write) -> std::io::Result<()> {
        writeln!(out, "step_hz\t{}\nstep\tforce_n", self.step_hz)?;
        for (step, force) in self.force_n.iter().enumerate() {
            writeln!(out, "{step}\t{force}")?;
        }
        out.flush()
    }
}

pub enum Drive {
    Free(Mallet),
    Prescribed(ForceHistory),
}

pub struct Stroke {
    pub samples: Vec<f64>,
    pub force: ForceHistory,
    /// Separation time exists only for a freely moving mallet.
    pub contact_time_s: Option<f64>,
    pub peak_force_n: f64,
    pub decay: Vec<DecayPoint>,
}

/// Mass-normalized bar at a sample boundary. Work and losses accumulate from rest.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BarEnergy {
    pub work_j: f64,
    pub kinetic_j: f64,
    pub strain_j: f64,
    pub rigid_j: f64,
    pub loss_j: f64,
    /// The explicit self-radiation part of loss_j, already removed from the bar.
    pub self_radiation_j: f64,
}

impl BarEnergy {
    pub fn residual_j(&self) -> f64 {
        self.work_j - self.kinetic_j - self.strain_j - self.rigid_j - self.loss_j
    }
}

pub struct DecayPoint {
    pub end_frame: usize,
    pub bar: BarEnergy,
    pub contact: Option<ContactEnergy>,
}

#[derive(Clone, Copy)]
pub struct ContactEnergy {
    pub mallet_j: f64,
    pub contact_j: f64,
    pub contact_residual_j: f64,
}

impl Stroke {
    pub fn write_decay(&self, mut out: impl std::io::Write, rate_hz: u32) -> std::io::Result<()> {
        writeln!(
            out,
            "end_frame\ttime_s\tpressure_rms_pa\twork_j\tkinetic_j\tstrain_j\trigid_j\tloss_j\tself_radiation_in_loss_j\tbar_residual_j\tmallet_j\tcontact_j\tcontact_residual_j"
        )?;
        let mut start = 0;
        for point in &self.decay {
            let end = point.end_frame;
            let time = end as f64 / f64::from(rate_hz);
            // A single pressure sample every millisecond can fall on the same zero crossing.
            let interval = &self.samples[start..end];
            let rms = (interval.iter().map(|p| p * p).sum::<f64>() / interval.len() as f64).sqrt();
            let b = point.bar;
            write!(
                out,
                "{end}\t{time}\t{rms}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                b.work_j,
                b.kinetic_j,
                b.strain_j,
                b.rigid_j,
                b.loss_j,
                b.self_radiation_j,
                b.residual_j()
            )?;
            if let Some(c) = point.contact {
                writeln!(
                    out,
                    "\t{}\t{}\t{}",
                    c.mallet_j, c.contact_j, c.contact_residual_j
                )?;
            } else {
                writeln!(out, "\t\t\t")?;
            }
            start = end;
        }
        out.flush()
    }
}

/// The audible reference ceilings except the displacement one: the bar has no supports, so after a hard
/// stroke its six free coordinates drift without bound. A steady drift does not radiate and the contact has
/// ended.
pub fn strike_budget() -> ModalAcousticTimeBudget {
    ModalAcousticTimeBudget {
        maximum_abs_displacement_m_sqrt_kg: 100.0,
        ..ModalAcousticTimeBudget::audible_reference()
    }
}

/// `bar_self_radiation on` adds each mode's own radiation to the loss row, so the loss must hold no air: an
/// in-air loss (any whose observation is not `-vacuum`, the 1 atm Howell row among them) is refused, or the
/// air would count twice. With no loss row the card is the lossless diagnostic plus radiation, and passes.
pub fn self_radiation_loss(loss: Option<&Loss>) -> Result<(), String> {
    match loss {
        Some(l) if !l.in_vacuum => Err("bar_self_radiation on needs a loss row measured in vacuum (an \
             observation id ending in -vacuum): an in-air loss already holds the bar's air share, so the air \
             would count twice"
            .into()),
        _ => Ok(()),
    }
}

/// The bar's modal oscillators: every band mode with its loss and receiver transfer, then the rigid
/// free-body coordinates (zero frequency, no direct radiation). With `self_radiation` (the card's
/// `bar_self_radiation on`), each band mode's damping ratio also gains max(W, 0)/omega for its own radiated
/// power W per unit modal velocity (`radiation::Transfers::self_radiation`): a negative W is below the BEM's
/// resolution and adds nothing. Without it, every ratio is the loss row's to the bit.
pub fn bar_modes(
    modes: &[ModePair],
    loss: Option<&Loss>,
    self_radiation: Option<&[f64]>,
    transfers: &[C64],
    rigid: usize,
) -> Vec<ModalAcousticMode> {
    let mut out: Vec<_> = modes
        .iter()
        .zip(transfers)
        .enumerate()
        .map(|(i, (m, p))| {
            let material = loss.map_or(0.0, |l| l.ratio(hz(m)));
            ModalAcousticMode {
                angular_frequency_rad_s: TAU * hz(m),
                damping_ratio: match self_radiation {
                    None => material,
                    Some(w) => material + w[i].max(0.0) / (TAU * hz(m)),
                },
                pressure_per_modal_velocity: *p,
            }
        })
        .collect();
    out.extend((0..rigid).map(|_| ModalAcousticMode {
        angular_frequency_rad_s: 0.0,
        damping_ratio: 0.0,
        pressure_per_modal_velocity: C64::ZERO,
    }));
    out
}

// Keep the scalar Body interface for external callers. An invalid reading
// must reach the render's finite-motion check, never a truncated dot product.
pub(super) fn station(model: &ModalAcousticTimeModel, projection: &[f64]) -> f64 {
    ModalPort::new(projection)
        .and_then(|port| port.displacement(model.states()))
        .unwrap_or(f64::NAN)
}

/// What the mallet loop needs of a body: its displacement at the strike node and a held-force step.
pub trait Body {
    /// Displacement at the strike node along the strike direction, from the retained modal states.
    /// A nonfinite result refuses the strike.
    fn strike_displacement(&self, projection: &[f64]) -> f64;
    /// One substep with held modal forces (flattened bar-mode order, rigid coordinates last).
    fn step(&mut self, forces: &[f64]) -> Result<(), String>;
    /// Receiver pressure after the substeps just taken; called once per output sample.
    fn sample(&mut self) -> Result<f64, &'static str>;
    /// Coupled bodies need their own storage and exchange terms.
    fn direct_energy(&self) -> Option<BarEnergy> {
        None
    }
    /// The narrow-band receiver's samples, when this body also keeps them apart from the ones it returns.
    fn take_narrow(&mut self) -> Vec<f64> {
        Vec::new()
    }
}

/// The bar alone in free air.
pub struct DirectBody {
    body: ModalAcousticTimeModel,
    workspace: ModalAcousticWorkspace,
    pressure: f64,
    energy: BarEnergy,
    radiation_shares: Vec<f64>,
}

impl DirectBody {
    pub fn new(
        card: &Card,
        modes: Vec<ModalAcousticMode>,
        self_radiation: Option<&[f64]>,
    ) -> Result<DirectBody, String> {
        let rate = step_rate(card)?;
        let body =
            ModalAcousticTimeModel::try_new_with_free_coordinates(rate, modes, strike_budget())
                .map_err(|e| format!("modal body: {e:?}"))?;
        let workspace = ModalAcousticWorkspace::new(&body);
        let mut radiation_shares = Vec::new();
        if let Some(weights) = self_radiation {
            let elastic = body
                .modes()
                .iter()
                .take_while(|m| m.angular_frequency_rad_s > 0.0);
            if weights.len() != elastic.clone().count() {
                return Err("self-radiation needs one weight per elastic mode".into());
            }
            for (mode, &w) in elastic.zip(weights) {
                // Both losses multiply the same integral of squared modal velocity.
                let ratio = w.max(0.0) / mode.angular_frequency_rad_s;
                if !w.is_finite() || ratio > mode.damping_ratio {
                    return Err("invalid self-radiation share of modal loss".into());
                }
                radiation_shares.push(if ratio > 0.0 {
                    ratio / mode.damping_ratio
                } else {
                    0.0
                });
            }
        }
        Ok(DirectBody {
            body,
            workspace,
            pressure: 0.0,
            energy: BarEnergy::default(),
            radiation_shares,
        })
    }

    pub fn model(&self) -> &ModalAcousticTimeModel {
        &self.body
    }
}

/// The bar alone, heard through the broadband observer. The bar's own model still steps and still carries
/// the narrow-band receiver, which is kept as a check: the observer only ever sees the forces, so the contact
/// and the narrow-band samples must replay a render without the observer bit for bit.
pub struct ObservedBody {
    direct: DirectBody,
    observer: BroadbandModalObserver,
    pressure: f64,
    narrow: Vec<f64>,
}

impl ObservedBody {
    pub fn new(direct: DirectBody, observer: BroadbandModalObserver) -> ObservedBody {
        ObservedBody {
            direct,
            observer,
            pressure: 0.0,
            narrow: Vec::new(),
        }
    }
}

impl Body for ObservedBody {
    fn direct_energy(&self) -> Option<BarEnergy> {
        self.direct.direct_energy()
    }

    fn strike_displacement(&self, projection: &[f64]) -> f64 {
        self.direct.strike_displacement(projection)
    }

    fn step(&mut self, forces: &[f64]) -> Result<(), String> {
        self.direct.step(forces)?;
        self.pressure = self
            .observer
            .step(forces)
            .map_err(|e| format!("broadband observer step: {e:?}"))?;
        Ok(())
    }

    fn sample(&mut self) -> Result<f64, &'static str> {
        let narrow = self.direct.sample()?;
        self.narrow.push(narrow);
        Ok(self.pressure)
    }

    fn take_narrow(&mut self) -> Vec<f64> {
        std::mem::take(&mut self.narrow)
    }
}

impl Body for DirectBody {
    fn direct_energy(&self) -> Option<BarEnergy> {
        let mut energy = self.energy;
        for (state, mode) in self.body.states().iter().zip(self.body.modes()) {
            let kinetic = 0.5 * state.velocity_m_sqrt_kg_per_s.powi(2);
            if mode.angular_frequency_rad_s == 0.0 {
                energy.rigid_j += kinetic;
            } else {
                energy.kinetic_j += kinetic;
                energy.strain_j +=
                    0.5 * (mode.angular_frequency_rad_s * state.displacement_m_sqrt_kg).powi(2);
            }
        }
        Some(energy)
    }

    fn strike_displacement(&self, projection: &[f64]) -> f64 {
        station(&self.body, projection)
    }

    fn step(&mut self, forces: &[f64]) -> Result<(), String> {
        let frame = self
            .body
            .step_into(forces, &mut self.workspace)
            .map_err(|e| format!("modal step: {e:?}"))?;
        self.pressure = frame.observer_pressure_pa;
        self.energy.work_j += frame.input_work_j;
        self.energy.loss_j += frame.viscous_dissipation_j;
        for (share, loss) in self
            .radiation_shares
            .iter()
            .zip(&frame.modal_viscous_losses)
        {
            self.energy.self_radiation_j += share * loss.energy_j;
        }
        Ok(())
    }

    fn sample(&mut self) -> Result<f64, &'static str> {
        Ok(self.pressure)
    }
}

/// Render one stroke. `projection` is each coordinate's (negated) displacement at the strike node:
/// every elastic mode, then the rigid coordinates.
pub fn render(
    card: &Card,
    body: &mut dyn Body,
    projection: &[f64],
    drive: Drive,
) -> Result<Stroke, String> {
    let substeps = card.substeps;
    let step_hz = step_rate(card)?;
    let port = ModalPort::new(projection)?;
    if !body.strike_displacement(projection).is_finite() {
        return Err("invalid strike projection or initial displacement".into());
    }
    let h = 1.0 / f64::from(step_hz);
    let (mut mallet, mut force) = match drive {
        Drive::Free(m) => (
            Some(m.launch(0.).map_err(|e| e.to_string())?),
            ForceHistory {
                step_hz,
                force_n: Vec::new(),
            },
        ),
        Drive::Prescribed(history) => {
            history.validate(card)?;
            (None, history)
        }
    };
    let mut forces = vec![0.0; projection.len()];
    let initial_j = mallet.map_or(0., |m| m.kinetic_j());
    let (mut contact_time_s, mut peak_force) = (None, 0.0_f64);
    let frames = (card.duration_s * f64::from(card.rate_hz)).round() as usize;
    let mut samples = Vec::with_capacity(frames);
    let mut decay = Vec::new();
    let stride = (card.rate_hz / 1000).max(1) as usize;
    let mut step = 0;
    for sample in 0..frames {
        for _ in 0..substeps {
            let mut next = mallet;
            if let Some(m) = mallet
                && contact_time_s.is_none()
            {
                let surface = body.strike_displacement(projection);
                let (position, speed) = m.motion();
                // A single stroke ends on the first clear return. The free
                // mass itself can also be used for repeated impacts.
                if position < surface && speed < 0.0 {
                    contact_time_s = Some(step as f64 * h);
                } else {
                    let (trial, load) = m.step(surface, h).map_err(|e| e.to_string())?;
                    force.force_n.push(load);
                    next = Some(trial);
                }
            }
            let load = force.force_n.get(step).copied().unwrap_or(0.0);
            peak_force = peak_force.max(load);
            port.force_into(load, &mut forces)?;
            body.step(&forces)
                .map_err(|e| format!("{e} at sample {sample}"))?;
            mallet = next;
            step += 1;
        }
        let pressure = body
            .sample()
            .map_err(|e| format!("{e} at sample {sample}"))?;
        if !pressure.is_finite() {
            return Err(format!("nonfinite receiver pressure at sample {sample}"));
        }
        samples.push(pressure);
        let end_frame = sample + 1;
        if (step <= force.force_n.len() || end_frame % stride == 0 || end_frame == frames)
            && let Some(bar) = body.direct_energy()
        {
            let contact = if let Some(m) = mallet {
                let contact_j = if contact_time_s.is_some() {
                    0.0
                } else {
                    m.stored_j(body.strike_displacement(projection))
                        .map_err(|e| e.to_string())?
                };
                let mallet_j = m.kinetic_j();
                Some(ContactEnergy {
                    mallet_j,
                    contact_j,
                    contact_residual_j: initial_j - mallet_j - contact_j - bar.work_j,
                })
            } else {
                None
            };
            decay.push(DecayPoint {
                end_frame,
                bar,
                contact,
            });
        }
    }
    if mallet.is_some() && !contact_time_s.is_some_and(|time| time > 0.0) {
        return Err("the mallet never separated within the render".into());
    }
    Ok(Stroke {
        samples,
        decay,
        force,
        contact_time_s,
        peak_force_n: peak_force,
    })
}
