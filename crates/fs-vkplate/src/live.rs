//! Streaming impact and force inputs on finite-difference structures.
//! [Live::from_assembly] binds explicit body, contact and node indices to a
//! physical trajectory. [Live::new] describes the browser presets using those
//! same interfaces. Motion and pressure come from [Instrument::try_step].

use crate::kit::{self, CymbalSpec, DrumSpec, Piece, BRONZE, OUT_RATE};
use crate::materials::KitMaterials;
use crate::*;
use fs_material::gas_species::input::{GasRecord, ThermochemicalPhase};
use std::sync::Arc;

/// Every piece the live kit knows, in the order a drummer names them.
pub const PIECES: [&str; 10] = ["kick", "snare", "snare-off", "tom-12", "tom-14", "hihat", "hihat-closed", "hihat-open", "crash", "ride"];

/// An inactive contact already described by the assembly, or a new one
/// between the probe and surface. Both use work-conjugate surface weights.
#[derive(Clone, Copy, Debug)]
pub enum ImpactInterface {
    Existing(usize),
    Create(Law),
}

/// Physical attachment of a free point mass to an impact surface. Body
/// indices are supplied by the caller and independent of insertion order.
#[derive(Clone, Copy, Debug)]
pub struct SurfaceImpact {
    pub surface: usize,
    pub probe: usize,
    pub interface: ImpactInterface,
    /// Radial extent for presentation and pointer gestures [m].
    pub radius_m: f64,
    /// Contact patch radius [m], zero for point interpolation.
    pub footprint_m: f64,
    /// Initial free flight above the instantaneous contact surface [m].
    pub clearance_m: f64,
}

/// Another free point mass that can land on the surface of a [Live]: a second hammer head, a fingertip beside
/// a thumb, one hailstone among others.
#[derive(Clone, Copy, Debug)]
pub struct Striker {
    /// What moves with the place of contact [kg].
    pub mass: f64,
    pub contact: Law,
    /// The load of its own soft matter as it lands side on, if it has any ([`crate::blunt_entry`]).
    pub entry: Option<crate::blunt_entry::BluntEntry>,
    /// Radius of its face [m]; zero is a point.
    pub patch_m: f64,
}

impl Striker {
    /// Five numbers, eight, nine or ten: mass [kg], F = k d^alpha (1 + mu d') in SI units, the radius of its face [m], then
    /// the density [kg/m^3], radius and length [m] of the soft matter that it lands on side on, then the angle [rad]
    /// between that side and the surface (0 if it is not given), then the radius [m] of the curve that the side has
    /// along its length (straight if it is not given).
    ///
    /// # Errors
    /// Refuses another count, a number that is not finite, soft matter without extent and an angle at which the end lands.
    pub fn from_numbers(values: &[f64]) -> Result<Self, String> {
        let wrong = || format!("a striker is five, eight, nine or ten finite numbers, not {values:?}");
        if values.iter().any(|v| !v.is_finite()) { return Err(wrong()); }
        let (&[mass, k, alpha, mu, patch_m], soft) = values.split_first_chunk::<5>().ok_or_else(wrong)?;
        let entry = match *soft {
            [] => None,
            [density, radius, length] => Some(crate::blunt_entry::BluntEntry::new(density, radius, length)?),
            [density, radius, length, pitch] => Some(crate::blunt_entry::BluntEntry::new(density, radius, length)?.pitched(pitch)?),
            [density, radius, length, pitch, along] => Some(crate::blunt_entry::BluntEntry::new(density, radius, length)?.curved(along, pitch)?),
            _ => return Err(wrong()),
        };
        Ok(Self { mass, contact: Law::Power { k, alpha, mu }, entry, patch_m })
    }
}

/// A signed force port on an assembly. Each (body, node, ratio) contributes
/// ratio × displacement to the measured travel and receives ratio × force.
/// Keep the handle with its assembly and clone them together.
#[derive(Clone)]
pub struct ForceActuator {
    patch: Vec<(usize, usize, f64)>,
    drive: usize,
    transition_end: f64,
    transition_seconds: f64,
}

impl ForceActuator {
    /// Attach unloaded. Opposite signs allow an internal push-pull pair.
    /// Ratios may include a lever advantage, so they need not sum to one.
    pub fn attach(ins: &mut Instrument, patch: &[(usize, usize, f64)]) -> Result<Self, String> {
        let mut nodes = std::collections::BTreeSet::new();
        for &(body, node, ratio) in patch {
            if !ins.bodies.get(body).is_some_and(|b| node < b.n)
                || !ratio.is_finite() || !nodes.insert((body, node)) {
                return Err("need distinct actuator nodes and finite force ratios".into());
            }
        }
        if !patch.iter().any(|&(_, _, ratio)| ratio != 0.) {
            return Err("need a nonzero force ratio".into());
        }
        let drive = ins.drives.len();
        ins.drives.extend(patch.iter().map(|&(body, node, _)| Drive { body, node, knots: vec![(0., 0.)] }));
        Ok(Self { patch: patch.to_vec(), drive, transition_end: ins.time(), transition_seconds: 0. })
    }

    fn drives<'a>(&self, ins: &'a Instrument) -> Result<&'a [Drive], String> {
        ins.drives.get(self.drive..).and_then(|d| d.get(..self.patch.len()))
            .filter(|ds| ds.iter().zip(&self.patch).all(|(d, &(b, n, _))| {
                d.body == b && d.node == n && ins.bodies.get(b).is_some_and(|body| n < body.w.len())
            })).ok_or_else(|| "force actuator was modified externally".to_string())
    }

    /// Current displacement conjugate to the applied force [m].
    pub fn displacement_m(&self, ins: &Instrument) -> Result<f64, String> {
        self.drives(ins)?;
        let x: f64 = self.patch.iter().map(|&(b, i, r)| r * ins.bodies[b].w[i]).sum();
        if !x.is_finite() { return Err("nonfinite actuator displacement".into()); }
        Ok(x)
    }

    /// Interrupt any current ramp from its present load. Validate every
    /// coordinate before changing any. Returns false for a repeated command.
    pub fn schedule(&mut self, ins: &mut Instrument, force_n: f64, transition_seconds: f64) -> Result<bool, String> {
        if !force_n.is_finite() {
            return Err("external force must be finite [N]".into());
        }
        if !transition_seconds.is_finite() || transition_seconds < 0.0 {
            return Err("force transition must be finite and nonnegative [s]".into());
        }
        let now = ins.time();
        let end = now + transition_seconds;
        if !end.is_finite() || (transition_seconds > 0.0 && end <= now) {
            return Err("force transition is outside the integration clock's range".into());
        }
        let mut held = self.transition_end <= now;
        let mut repeated = self.transition_seconds == transition_seconds;
        for (drive, &(_, _, ratio)) in self.drives(ins)?.iter().zip(&self.patch) {
            let current = drive.at(now);
            let target = ratio * force_n;
            if !target.is_finite() || !current.is_finite()
                || (transition_seconds > 0.0 && !(target - current).is_finite()) {
                return Err("force ramp is not representable".into());
            }
            held &= current == target;
            repeated &= drive.knots.last().is_some_and(|&(_, f)| f == target);
        }
        if held || repeated { return Ok(false); }
        for (drive, &(_, _, ratio)) in ins.drives[self.drive..].iter_mut().zip(&self.patch) {
            let current = drive.at(now);
            drive.knots.clear();
            if transition_seconds > 0.0 { drive.knots.push((now, current)); }
            drive.knots.push((end, ratio * force_n));
        }
        self.transition_end = end;
        self.transition_seconds = transition_seconds;
        Ok(true)
    }

    /// The ramp under way, out or in. Its knots belong to the instrument's drives.
    pub(crate) fn pass_on(&mut self, c: &mut crate::suspended::Carry) -> Result<(), String> {
        c.real(&mut self.transition_end)?;
        c.real(&mut self.transition_seconds)
    }
}

/// A clone holds every bit of the piece's state, so it steps exactly as the original would from
/// there on. The browser kit keeps a clone of each grid it builds and times, and plays the chosen
/// grid's clone, so that grid is not settled a second time.
#[derive(Clone)]
pub struct Live {
    pub ins: Instrument,
    pub name: String,
    /// The struck body and its radial extent [m].
    pub target: usize,
    pub radius: f64,
    /// (point-mass body, contact) slots shared by successive, non-overlapping impacts.
    pub(crate) strikers: Vec<(usize, usize)>,
    /// Further kinds of striker, each with its own slots of the same sort, made as they are needed.
    pub(crate) kinds: Vec<(Striker, Vec<(usize, usize)>, Option<crate::unresolved_dimple::UnresolvedDimple>)>,
    oversample: usize,
    /// Output frames per step of a solver slower than its output, and how many of them the last step has given.
    pub(crate) frames_per_step: usize,
    pub(crate) phase: usize,
    pub(crate) heard: OutputFilter,
    /// Further receivers of the same solve, each with its own filter and
    /// its pressure [Pa] at the last frame. They change nothing that is heard
    /// at the first and never wake or keep awake the piece.
    pub(crate) others: Vec<(OutputFilter, f64)>,
    /// The first receiver stands before a body that stands free ([`Live::heard_round`]): the others are its own.
    pub(crate) round: Option<crate::end_shadow::RoundTheRims>,
    /// Striker face radius (a felt beater) or 0 for a stick tip.
    foot: f64,
    clearance_m: f64,
    /// Browser presets may suspend a settled, unforced interval. An arbitrary
    /// measurement rig can have long propagation delays or future drive knots.
    suspend_when_quiet: bool,
    /// What the struck sheet's grid lacks under the probe's own patch.
    dimple: Option<crate::unresolved_dimple::UnresolvedDimple>,
    /// The body that holds the struck plate's short waves (`short_waves`).
    short: Option<usize>,
    /// Rate at which a drag in proportion to mass stops all motion while an initial load settles [1/s].
    settling_drag: Option<f64>,
    pub(crate) asleep: bool,
    pub(crate) quiet_samples: usize,
    pub(crate) ke_peak: f64,
    pub(crate) sleep_frames: usize,
    pub(crate) sleep_peak: f64,
    pub(crate) sleep_force: f64,
    /// Optional external nodal force with an independently scheduled ramp.
    pub(crate) pedal: Option<ForceActuator>,
    /// Kinetic energy of every elastic body after the last block [J].
    pub kinetic: f64,
    /// Largest contact force of the last block [N].
    pub force: f64,
    pub strokes: u64,
    // Complete immutable source authority for this trajectory, including
    // canonical species/thermodynamic/transport receipts when supplied.
    atmosphere_source: Option<Arc<GasRecord>>,
}

/// Most receivers one streaming solve can carry.
pub const MAX_RECEIVERS: usize = 48;
/// Stays awake this long after the motion has died away.
const QUIET_S: f64 = 0.3;
const SLEEP_FRAMES: usize = 128;
const HIHAT_PREPARE_MIN_S: f64 = 0.5;
const HIHAT_PREPARE_EXTRA_S: f64 = 8.0;

/// The state a declarative gas record describes: `T_K P_Pa RH`, or a mixture of species.
///
/// # Errors
/// Refuses a malformed record and a state outside the gas model.
pub fn gas_record(record: &str) -> Result<GasState, String> {
    let mut fields = record.split_ascii_whitespace();
    let gas = fs_material::gas_species::input::read_gas_state(&mut fields, None)
        .map_err(|e| e.to_string())?;
    if fields.next().is_some() {
        return Err("unexpected fields after the gas record".into());
    }
    Ok(gas)
}

impl Live {
    pub fn new(piece: &str, scale: f64) -> Result<Live, String> {
        Self::with_gas(piece, scale, standard_gas())
    }

    /// One shared hi-hat with a 2 mm rest opening and an explicitly prescribed initial
    /// downward pedal force [N]. A nonzero initial load is settled before playback;
    /// subsequent pedal commands move the same cymbals without resetting their motion.
    /// Preparation renders at least 0.5 s, then allows up to 8 s more for the
    /// ordinary quiet condition. An unsettled or nonfinite initial state refuses.
    pub fn with_hihat_pedal(scale: f64, initial_pedal_n: f64) -> Result<Live, String> {
        if !initial_pedal_n.is_finite() || initial_pedal_n < 0.0 {
            return Err("hi-hat pedal force must be finite and nonnegative [N]".into());
        }
        let mut live = Self::new("hihat", scale)?;
        live.prepare_hihat_pedal(initial_pedal_n)?;
        Ok(live)
    }

    /// Prepare the shared hi-hat before its first strike, retaining the material
    /// and atmosphere sources selected by its constructor. The initial load uses
    /// the same 120 ms force ramp and bounded physical settle as `with_hihat_pedal`.
    /// A refusal leaves this instrument's entire trajectory unchanged.
    pub fn prepare_hihat_pedal(&mut self, initial_pedal_n: f64) -> Result<(), String> {
        if !initial_pedal_n.is_finite() || initial_pedal_n < 0.0 {
            return Err("hi-hat pedal force must be finite and nonnegative [N]".into());
        }
        if !self.suspend_when_quiet || self.pedal.is_none() {
            return Err("pedal preparation requires the shared hihat instrument".into());
        }
        if self.strokes != 0 || !self.ins.strikes.is_empty() {
            return Err("hi-hat pedal preparation must precede the first strike".into());
        }
        let mut prepared = self.clone();
        prepared.set_hihat_pedal(initial_pedal_n, 0.12)?;
        // A newly built open pair stays bitwise identical to ordinary open play.
        // Releasing a previously commanded load still runs its physical settle.
        if initial_pedal_n > 0.0 || prepared.pedal.as_ref()
            .is_some_and(|pedal| pedal.transition_end > prepared.ins.time()) {
            prepared.settle_initial_hihat_load()?;
        }
        *self = prepared;
        Ok(())
    }

    fn settle_initial_hihat_load(&mut self) -> Result<(), String> {
        let minimum = (HIHAT_PREPARE_MIN_S * OUT_RATE).round() as usize;
        let limit = minimum + (HIHAT_PREPARE_EXTRA_S * OUT_RATE).round() as usize;
        let mut rendered = 0;
        let mut scratch = [0.0; SLEEP_FRAMES];
        // Ordinary rendering preserves all physical and causal output state.
        // Only its unchanged quiet gate may stop the motion and clear its filter.
        let kept = self.settling_drag.map(|rate| (-rate * SLEEP_FRAMES as f64 / OUT_RATE).exp());
        while rendered < minimum || !self.asleep() {
            if rendered == limit {
                return Err(format!("hi-hat initial load did not become quiescent within {} s",
                    HIHAT_PREPARE_MIN_S + HIHAT_PREPARE_EXTRA_S));
            }
            let boundary = if rendered < minimum { minimum } else { limit };
            let count = scratch.len().min(boundary - rendered);
            self.try_render(&mut scratch[..count], 1.0)
                .map_err(|error| format!("hi-hat initial load failed after {rendered} frames: {error}"))?;
            if scratch[..count].iter().any(|sample| !sample.is_finite()) || !self.kinetic.is_finite() {
                return Err("hi-hat initial load produced nonfinite state during preparation".into());
            }
            rendered += count;
            let Some(kept) = kept.filter(|_| self.pedal.as_ref().is_none_or(|p| self.ins.time() >= p.transition_end)) else { continue };
            for body in &mut self.ins.bodies {
                for (before, now) in body.wp.iter_mut().zip(&body.w) { *before = now - kept * (now - *before); }
                body.sync();
            }
        }
        Ok(())
    }

    /// A declarative temperature/pressure/humidity or species-mixture record,
    /// using the same parser as native material-driven acoustic scenarios.
    /// This constructs a new physical trajectory; it does not alter a ringing
    /// instrument or erase its stored energy by changing coefficients in place.
    pub fn with_gas_record(piece: &str, scale: f64, record: &str) -> Result<Live, String> {
        Self::with_gas(piece, scale, gas_record(record)?)
    }

    /// A complete source record reaches every original gas-dependent operator
    /// before settling. Copies retain the same immutable source authority.
    pub fn with_resolved_atmosphere(piece: &str, scale: f64, record: GasRecord,
        materials: Option<KitMaterials>) -> Result<Live, String> {
        let mut live = Self::build(piece, scale, *record.state(), materials.as_ref())?;
        live.atmosphere_source = Some(Arc::new(record));
        Ok(live)
    }

    /// Shared canonical source-packet admission for native and browser callers.
    /// Empty `water_species` explicitly means none; phase must be `frozen` or
    /// `liquid-water`. No species, coefficients or phase policy are defaulted.
    pub fn with_gas_source_packet(piece: &str, scale: f64, record: &str,
        bytes: &[u8], lengths: &[u32], water_species: &str, phase: &str,
        materials: Option<KitMaterials>) -> Result<Live, String> {
        let phase = match phase {
            "frozen" => ThermochemicalPhase::FrozenGas,
            "liquid-water" => ThermochemicalPhase::LiquidWaterLimit,
            _ => return Err("gas source phase must be frozen or liquid-water".into()),
        };
        let source = fs_material::gas_species::input::packs::read_source_packet(
            record, bytes, lengths,
            if water_species.is_empty() { None } else { Some(water_species) }, phase,
        ).map_err(|error| error.to_string())?;
        Self::with_resolved_atmosphere(piece, scale, source, materials)
    }

    /// Original thermodynamic models, transport claims and pack identities.
    pub fn atmosphere_source(&self) -> Option<&GasRecord> { self.atmosphere_source.as_deref() }

    /// Number of canonical species source triples retained by this trajectory.
    pub fn gas_source_species(&self) -> usize {
        match self.atmosphere_source() {
            Some(GasRecord::Thermochemical(source)) => source.source_packs().len(),
            _ => 0,
        }
    }

    /// Material-card data and gas state reach the same live solver before
    /// settling; cloning or overlapping strokes retain the complete binding.
    pub fn with_materials_record(piece: &str, scale: f64, record: &str, materials: KitMaterials) -> Result<Live, String> {
        Self::with_materials(piece, scale, gas_record(record)?, materials)
    }

    pub fn with_materials(piece: &str, scale: f64, gas: GasState, materials: KitMaterials) -> Result<Live, String> {
        Self::build(piece, scale, gas, Some(&materials))
    }

    /// Build every gas-dependent loading and observation operator from one
    /// coherent immutable snapshot before settling or playing the instrument.
    pub fn with_gas(piece: &str, scale: f64, gas: GasState) -> Result<Live, String> {
        Self::build(piece, scale, gas, None)
    }

    fn build(piece: &str, scale: f64, gas: GasState, materials: Option<&KitMaterials>) -> Result<Live, String> {
        gas.validate_coherence().map_err(|e| e.to_string())?;
        if !(scale.is_finite() && (1.0..=12.0).contains(&scale)) {
            return Err(format!("grid scale {scale} outside [1, 12]"));
        }
        let drum = |mut d: DrumSpec| -> Result<(Piece, f64, f64), String> {
            d.grid *= scale;
            // Keep the physical preset's internal clock; output remains 48 kHz.
            let foot = if materials.is_some() { 0.0 } else { d.striker.2 };
            let piece = match materials {
                Some(m) => kit::drum_with_materials(&d, &[], gas, m)?,
                None => kit::drum_with_gas(&d, &[], gas)?,
            };
            Ok((piece, d.radius, foot))
        };
        let cym = |mut c: CymbalSpec| -> Result<(Piece, f64, f64), String> {
            c.grid *= scale;
            let piece = match materials {
                Some(m) => kit::cymbal_with_materials(&c, &[], gas, m)?,
                None => kit::cymbal_with_gas(&c, &[], gas)?,
            };
            Ok((piece, c.radius, 0.0))
        };
        let rim = *kit::HIHAT_RIM_LAW;
        let hat = kit::hihat_spec().0.radius;
        let hihat = |gap, pedal| match materials {
            Some(m) => kit::hihat_grid_mu_with_materials(gap, pedal, &[], rim, 0.8, scale, *kit::BRONZE_RIM_FRICTION, gas, m),
            None => kit::hihat_grid_mu_with_gas(gap, pedal, &[], rim, 0.8, scale, *kit::BRONZE_RIM_FRICTION, gas),
        };
        let (mut p, radius, foot) = match piece {
            "kick" => drum(kit::kick())?,
            "snare" => drum(kit::snare())?,
            "snare-off" => drum(kit::snare_wires_off())?,
            "tom-12" => drum(kit::tom(12.0))?,
            "tom-14" => drum(kit::tom(14.0))?,
            "hihat" => (hihat(0.002, 0.0)?, hat, 0.0),
            "hihat-closed" => (hihat(0.0, 80.0)?, hat, 0.0),
            "hihat-open" => (hihat(0.002, 0.0)?, hat, 0.0),
            "crash" => cym(kit::crash())?,
            "ride" => cym(kit::ride())?,
            other => return Err(format!("unknown piece {other}")),
        };
        let ins = &mut p.instrument;
        let stick = ins.bodies.len() - 1; // every kit piece adds its striker last
        let interface = if ins.contacts.last().is_some_and(|c| c.b.iter().any(|&(b, _, _)| b == stick)) {
            ImpactInterface::Existing(ins.contacts.len() - 1)
        } else {
            // hi-hats and cymbals: one stick contact, moved to wherever the next stroke lands
            let tip = if matches!(piece, "hihat" | "hihat-open" | "hihat-closed") {
                *kit::HIHAT_STICK_TIP_RADIUS_M
            } else if piece == "ride" { 0.004 } else if piece == "crash" { 0.008 } else { 0.005 };
            let law = materials.map_or_else(|| kit::hertz_stick(tip, BRONZE.0, BRONZE.1), KitMaterials::impact_law);
            ImpactInterface::Create(law)
        };
        // Closed rim contacts frequently reach a rounded Newton fixed point.
        // Open-rim chatter keeps its existing solve policy.
        if piece == "hihat-closed" {
            for rim in &mut ins.contacts {
                rim.fixed_point_exit = true;
            }
        }
        let force_node = if piece == "hihat" {
            let rod = ins.bodies.iter().position(|b| b.name == "rod")
                .ok_or_else(|| "shared hi-hat is missing its pull rod".to_string())?;
            Some((rod, 0))
        } else { None };
        // The loaded rim uses the full receiver clock while it settles.
        let preload_s = if piece == "hihat-closed" { 0.0 } else { p.settle };
        let binding = SurfaceImpact {
            surface: 0, probe: stick, interface, radius_m: radius,
            footprint_m: foot, clearance_m: 2e-4,
        };
        let mut live = Self::from_assembly(p.instrument, binding, force_node, preload_s)
            .map_err(|error| format!("{piece} at scale {scale}: {error}"))?;
        live.name = piece.into();
        live.suspend_when_quiet = true;
        if piece == "hihat-closed" {
            live.settle_initial_hihat_load()?;
        }
        Ok(live)
    }

    /// Bind a cold mechanical assembly with its pressure receivers. The first
    /// is the one that is rendered; `other_pressures` reads the rest. The
    /// optional external force targets an arbitrary (body, node) coordinate.
    /// The physical clock determines the integer decimation ratio. A preload
    /// advances the unstruck solver, retaining its full delay history. The
    /// assembly clock continues through silent blocks, including free flight.
    pub fn from_assembly(mut ins: Instrument, impact: SurfaceImpact,
        force_node: Option<(usize, usize)>, preload_s: f64) -> Result<Live, String> {
        let SurfaceImpact { surface: target, probe: stick, interface,
            radius_m: radius, footprint_m: foot, clearance_m } = impact;
        let Some((oversample, frames_per_step)) = kit::clock_ratio(ins.rate) else {
            return Err(format!("a solver at {} Hz cannot be read at {OUT_RATE} Hz: it takes 1 to 32 steps per output frame, or 2 to 4 frames per step", ins.rate));
        };
        if !(1..=MAX_RECEIVERS).contains(&ins.mics.len()) || ins.step_index != 0 || !ins.strikes.is_empty()
            || !preload_s.is_finite() || !(0.0..=8.5).contains(&preload_s)
        {
            return Err("need a cold assembly, 1 to 48 pressure receivers and 0..=8.5 s preload".into());
        }
        let Some(surface) = ins.bodies.get(target) else { return Err("missing impact surface".into()) };
        let Some(probe) = ins.bodies.get(stick) else { return Err("missing probe mass".into()) };
        if target == stick || surface.n < 2 || surface.xy.len() != surface.n
            || !surface.xy.iter().flatten().all(|x| x.is_finite()) || !surface.h.is_finite() || surface.h <= 0.0
            || !radius.is_finite() || radius <= 0.0 || !foot.is_finite() || foot < 0.0
            || !clearance_m.is_finite() || clearance_m < 0.0 || probe.n != 1 || probe.radiates
            || probe.mass.len() != 1 || !probe.mass[0].is_finite() || probe.mass[0] <= 0.0
        {
            return Err("impact requires a surface, a separate free point mass and finite geometry".into());
        }
        if let Some((body, node)) = force_node {
            if body == stick || !ins.bodies.get(body).is_some_and(|b| node < b.n) {
                return Err("external force node must belong to the structure".into());
            }
        }
        let name = surface.name.clone();
        let contact = match interface {
            ImpactInterface::Existing(index) => {
                let Some(c) = ins.contacts.get(index) else { return Err("missing probe contact".into()) };
                if c.active || c.b != [(stick, 0, 1.0)] || c.a.iter().any(|&(b, i, _)| b != target || i >= surface.n)
                    || c.crush.is_some() || c.retardation_s.is_some() {
                    return Err("need an inactive surface-to-probe power contact".into());
                }
                index
            }
            ImpactInterface::Create(law) => {
                let mut c = Contact::new(vec![(target, 0, 1.0)], vec![(stick, 0, 1.0)], 0.0, law);
                c.active = false;
                ins.contacts.push(c);
                ins.contacts.len() - 1
            }
        };
        let Law::Power { k, alpha, mu } = ins.contacts[contact].law;
        if !k.is_finite() || k <= 0.0 || !alpha.is_finite() || alpha < 1.0 || !mu.is_finite() || mu < 0.0 {
            return Err("need a positive power-law stiffness, exponent >= 1 and nonnegative loss".into());
        }
        ins.validate_mutual_radiation()?;
        ins.validate_bending_loss_clock()?;
        let (ratio, who) = ins.stability();
        if !ratio.is_finite() || ratio >= 0.95 {
            return Err(format!("leapfrog unstable ({ratio:.3}, {who})"));
        }
        let mut out = vec![0.0; ins.mics.len()];
        for _ in 0..(preload_s * ins.rate).round() as usize {
            ins.try_step(&mut out).map_err(|error| format!("initial load failed: {error}"))?;
        }
        let pedal = force_node.map(|(body, node)| ForceActuator::attach(&mut ins, &[(body, node, 1.)])).transpose()?;
        let others = (1..ins.mics.len()).map(|_| (OutputFilter::new(oversample, frames_per_step), 0.0)).collect();
        Ok(Live {
            others,
            round: None,
            ins, name, target, radius, strikers: vec![(stick, contact)], kinds: Vec::new(), foot, clearance_m,
            oversample, frames_per_step, phase: 0, heard: OutputFilter::new(oversample, frames_per_step),
            suspend_when_quiet: false, dimple: None, short: None, asleep: false, quiet_samples: 0, ke_peak: 0.0,
            kinetic: 0.0, force: 0.0, strokes: 0,
            settling_drag: None, sleep_frames: 0, sleep_peak: 0.0, sleep_force: 0.0,
            pedal,
            atmosphere_source: None,
        })
    }

    /// Heard as `body` stands free, not as its ends would be heard in the wall that each of them is solved in: sound
    /// goes round the rims, and what an end sends away from the listener still comes ([`crate::end_shadow`]). The one
    /// receiver and its floor become a receiver before each end, and before each end's image in the floor.
    ///
    /// # Errors
    /// Refuses a piece that has begun, one with several receivers or a receiver that is not heard as in a wall, and
    /// what [`crate::end_shadow::FreeCylinder::paths`] refuses.
    pub fn heard_round(mut self, body: crate::end_shadow::FreeCylinder) -> Result<Live, String> {
        if self.round.is_some() { return Err("a body is stood free once".into()); }
        let round = crate::end_shadow::stand_free(&mut self.ins, body)?;
        self.others = (1..self.ins.mics.len())
            .map(|_| (OutputFilter::new(self.oversample, self.frames_per_step), 0.0)).collect();
        self.round = Some(round);
        Ok(self)
    }

    /// With its shape passes on a quarter of the grid where the piece allows it: the same physics in other last
    /// bits ([`Instrument::fold_mirror_images`]).
    #[must_use]
    pub fn folding_mirrors(mut self) -> Live {
        self.ins.fold_mirror_images();
        self
    }

    /// An initial load settles against a drag in proportion to mass (dynamic relaxation, Day 1965) that alone would
    /// stop a motion at `rate` [1/s]. Pressed rims ring for many seconds and only the rest they come to is wanted; near
    /// critical for the slowest motion, the load sinking on its spring, the drag brings that rest soonest. It acts
    /// in no other call.
    #[must_use]
    pub fn settling_by_drag(mut self, rate: f64) -> Live {
        self.settling_drag = Some(rate);
        self
    }

    /// Every stroke sinks into the struck sheet as its own round patch of radius `patch_m` would, also where
    /// that is smaller than the grid's cell (`unresolved_dimple`). Such a stroke lands on nine nodes
    /// ([`Body::spline_footprint`]): on fewer the sheet is as stiff or as soft as the place between the nodes makes
    /// it, and a hard body bounces on a single one. Strikers added later sink by their own patches.
    ///
    /// # Errors
    /// Refuses a surface without tension, whose grid already holds the give under a point.
    pub fn giving_under_patch(mut self, patch_m: f64) -> Result<Live, String> {
        self.dimple = Some(crate::unresolved_dimple::UnresolvedDimple::new(&self.ins.bodies[self.target], patch_m)?);
        Ok(self)
    }

    /// Every stroke also drives body `short`, the struck plate's waves that its grid cannot carry
    /// ([`Body::short_waves`]).
    ///
    /// # Errors
    /// Refuses a body that is not there or holds no such waves.
    pub fn with_short_waves(mut self, short: usize) -> Result<Live, String> {
        if !self.ins.bodies.get(short).is_some_and(|b| !b.short_wave_hz().is_empty()) {
            return Err(format!("body {short} holds no short waves"));
        }
        self.short = Some(short);
        Ok(self)
    }

    /// Stop stepping while nothing moves, until the next stroke or force: for a player, whose instruments
    /// are silent most of the time. Not for a measurement, whose receivers may still wait for a late sound.
    #[must_use]
    pub fn sleeping_when_quiet(mut self) -> Live {
        self.suspend_when_quiet = true;
        self
    }

    /// Prescribe downward force on the shared hi-hat's pull rod [N], ramped from its
    /// current force over `transition_seconds`. This is an external mechanical input,
    /// not a stick stroke or a PCM envelope. Zero force releases the return spring.
    /// Repeating the same target and duration retains an unfinished ramp's endpoint;
    /// a changed duration explicitly replaces it from the current force.
    /// Fixed `hihat-open`/`hihat-closed` presets refuse because they have different rest gaps.
    pub fn set_hihat_pedal(&mut self, force_n: f64, transition_seconds: f64) -> Result<(), String> {
        if !force_n.is_finite() || force_n < 0.0 {
            return Err("hi-hat pedal force must be finite and nonnegative [N]".into());
        }
        self.schedule_force(-force_n, transition_seconds)
    }

    /// Prescribe signed force in the actuator's displacement coordinate [N].
    /// Interrupting a ramp reads the current force before replacing its knots.
    pub fn schedule_force(&mut self, force_n: f64, transition_seconds: f64) -> Result<(), String> {
        let pedal = self.pedal.as_mut().ok_or_else(||
            "this assembly has no force actuator".to_string())?;
        if pedal.schedule(&mut self.ins, force_n, transition_seconds)? {
            self.asleep = false;
            self.quiet_samples = 0;
        }
        Ok(())
    }

    /// Strike at (x, y) [m] from the centre of the playing surface with the stick (or beater)
    /// moving at `speed` [m/s]; it lands on the next step. Overlapping impacts get separate
    /// strikers on the same surface, including calls made before any samples are rendered.
    pub fn strike(&mut self, x: f64, y: f64, speed: f64) {
        // Pointer controls retain their radius and speed envelope; what lies outside it lands nowhere.
        let _ = self.land(None, x, y, speed);
    }

    /// Give this piece another kind of striker and return its number for [`Live::strike_by`].
    ///
    /// # Errors
    /// Refuses a mass that is not positive and finite and a patch that is negative or not finite.
    pub fn add_striker(&mut self, striker: Striker) -> Result<usize, String> {
        if !(striker.mass > 0.0 && striker.mass.is_finite() && striker.patch_m >= 0.0 && striker.patch_m.is_finite()) {
            return Err("a striker needs a positive finite mass and a nonnegative finite patch".into());
        }
        let dimple = match self.dimple {
            Some(_) if striker.patch_m > 0.0 =>
                Some(crate::unresolved_dimple::UnresolvedDimple::new(&self.ins.bodies[self.target], striker.patch_m)?),
            _ => None,
        };
        self.kinds.push((striker, Vec::new(), dimple));
        Ok(self.kinds.len() - 1)
    }

    /// [`Live::strike`] with a striker of another kind.
    ///
    /// # Errors
    /// Refuses a kind that was never added, a place that is not finite and a speed that is not positive.
    pub fn strike_by(&mut self, kind: usize, x: f64, y: f64, speed: f64) -> Result<(), String> {
        if kind >= self.kinds.len() { return Err(format!("no striker {kind}: this piece was given {}", self.kinds.len())); }
        self.land(Some(kind), x, y, speed)
    }

    fn land(&mut self, kind: Option<usize>, x: f64, y: f64, speed: f64) -> Result<(), String> {
        if !speed.is_finite() || speed <= 0.0 || !x.is_finite() || !y.is_finite() {
            return Err("need a finite place and a positive finite speed".into());
        }
        let speed = speed.min(12.0);
        let r = (x * x + y * y).sqrt();
        if !r.is_finite() { return Err("need a finite place".into()); }
        let lim = 0.97 * self.radius;
        let (x, y) = if r > lim { (x * lim / r, y * lim / r) } else { (x, y) };
        let patch_m = kind.map_or(self.foot, |k| self.kinds[k].0.patch_m);
        let sheet = &self.ins.bodies[self.target];
        // A patch that the grid cannot tell from a point is laid on nine nodes, and the dent makes up the rest.
        let fp = kind.map_or(self.dimple.as_ref(), |k| self.kinds[k].2.as_ref())
            .and_then(|dimple| sheet.spline_footprint(x, y).filter(|nine| dimple.missing(sheet, nine) > 0.0))
            .unwrap_or_else(|| sheet.footprint(x, y, patch_m));
        self.launch(kind, &fp, speed)?;
        if let Some(short) = self.short {
            let waves = &self.ins.bodies[short];
            let (grid, shapes) = (waves.long_waves_at(&fp), waves.short_waves_at(x, y, patch_m));
            let landing = self.ins.strikes.last().map(|s| s.contact);
            if let Some(contact) = landing {
                let on_grid = grid.into_iter().map(|(node, w)| (self.target, node, w));
                self.ins.contacts[contact].a = on_grid.chain(shapes.into_iter().map(|(mode, w)| (short, mode, w))).collect();
            }
        }
        Ok(())
    }

    /// Launch a point probe at the supplied speed [m/s]. Each pair gives a
    /// surface node and its share of the normal traction. The same weights
    /// interpolate displacement and distribute the equal and opposite force.
    pub fn launch_probe(&mut self, patch: &[(usize, f64)], speed: f64) -> Result<(), String> {
        self.launch(None, patch, speed)
    }

    fn launch(&mut self, kind: Option<usize>, patch: &[(usize, f64)], speed: f64) -> Result<(), String> {
        let surface = self.ins.bodies.get(self.target).ok_or("missing impact surface")?;
        let mass = kind.map_or(self.ins.bodies[self.strikers[0].0].mass[0], |k| self.kinds[k].0.mass);
        if speed <= 0.0 || !(0.5 * mass * speed * speed).is_finite()
            || patch.is_empty()
            || patch.iter().any(|&(node, w)| node >= surface.n || !w.is_finite() || w < 0.0)
            || (patch.iter().map(|&(_, w)| w).sum::<f64>() - 1.0).abs() > 8.0 * f64::EPSILON * patch.len() as f64
        {
            return Err("need a positive finite impact speed and nonnegative surface weights summing to one".into());
        }
        let t = self.ins.time();
        self.ins.strikes.retain(|s| !s.done);
        let (stick, contact) = self.available_striker(kind);
        let c = &mut self.ins.contacts[contact];
        if let Some(dimple) = kind.map_or(self.dimple.as_ref(), |k| self.kinds[k].2.as_ref()) {
            c.series_compliance = dimple.missing(&self.ins.bodies[self.target], patch);
        }
        c.a = patch.iter().map(|&(k, w)| (self.target, k, w)).collect();
        self.ins.strikes.push(Strike { time: t, striker: stick, contact, speed, clear: self.clearance_m, done: false });
        self.asleep = false;
        self.quiet_samples = 0;
        self.strokes += 1;
        Ok(())
    }

    /// Swing a rod of this assembly onto everything in `touches` (see `Instrument::swing`), the
    /// first of them at `speed` [m/s]. The usual striker keeps its own flight.
    pub fn swing(&mut self, rod: &swung_rod::FreeRod, body: usize, pivot: f64, speed: f64, touches: &[swung_rod::Touch]) -> Result<(), String> {
        self.ins.swing(rod, body, pivot, speed, self.clearance_m, touches)?;
        self.asleep = false;
        self.quiet_samples = 0;
        self.strokes += 1;
        Ok(())
    }

    fn available_striker(&mut self, kind: Option<usize>) -> (usize, usize) {
        for &(stick, contact) in kind.map_or(&self.strikers, |k| &self.kinds[k].1) {
            if self.ins.strikes.iter().any(|s| !s.done && s.striker == stick) {
                continue;
            }
            let c = &self.ins.contacts[contact];
            if !c.active {
                return (stick, contact);
            }
            if c.force != 0.0 {
                continue;
            }
            // Zero force alone also describes a newly launched stick still approaching the
            // surface. Reuse only after separation with no closing relative motion. Read the
            // bodies' current state: later contacts may have changed a cached penetration.
            let mut now = -c.gap;
            let mut previous = -c.gap;
            for (side, sign) in [(&c.a, 1.0), (&c.b, -1.0)] {
                for &(body, node, weight) in side {
                    let b = &self.ins.bodies[body];
                    now += sign * weight * b.w[node];
                    previous += sign * weight * b.wp[node];
                }
            }
            if now <= 0.0 && now <= previous {
                return (stick, contact);
            }
        }

        self.add_slot(kind)
    }

    /// One more striker of this kind, waiting, with its contact.
    pub(crate) fn add_slot(&mut self, kind: Option<usize>) -> (usize, usize) {
        // Only a non-radiating point mass and its contact are added. Surface indices and
        // microphone taps remain valid; re-preparing the instrument would erase its delay
        // buffers. The contact queue already grows its per-body marks when bodies are added.
        let (template_stick, template_contact) = self.strikers[0];
        let mass = kind.map_or(self.ins.bodies[template_stick].mass[0], |k| self.kinds[k].0.mass);
        let stick = self.ins.add(Body::point("striker", mass));
        let template = &self.ins.contacts[template_contact];
        let (law, entry) = kind.map_or((template.law, template.entry), |k| (self.kinds[k].0.contact, self.kinds[k].0.entry));
        let mut c = Contact::new(Vec::new(), vec![(stick, 0, 1.0)], template.gap, law);
        c.entry = entry;
        c.series_compliance = if kind.is_none() { template.series_compliance } else { 0.0 };
        c.fixed_point_exit = template.fixed_point_exit;
        c.active = false;
        self.ins.contacts.push(c);
        let contact = self.ins.contacts.len() - 1;
        match kind {
            None => self.strikers.push((stick, contact)),
            Some(k) => self.kinds[k].1.push((stick, contact)),
        }
        (stick, contact)
    }

    pub fn asleep(&self) -> bool {
        self.asleep
    }

    /// Read-only access to the actual instrument, including its source
    /// operators and last solved physical state. Does not advance playback.
    pub fn instrument(&self) -> &Instrument { &self.ins }

    /// The force of this contact also pushes on the frame that carries the solved bodies ([`Instrument::push_frame`]).
    pub fn push_frame(&mut self, contact: usize, at: [f64; 2], facing: f64) -> Result<(), String> {
        self.ins.push_frame(0, contact, at, facing)
    }

    /// Output-filter latency, separate from acoustic travel and device/FIFO latency.
    pub fn filter_latency_frames(&self) -> usize {
        self.heard.delay_frames() + if self.round.is_some() { crate::end_shadow::LEAD } else { 0 }
    }

    /// Fill `out` with the next samples at 48 kHz: microphone pressure [Pa] times `gain`.
    /// While asleep nothing is stepped and the block is exact silence.
    pub fn render(&mut self, out: &mut [f32], gain: f64) {
        self.try_render(out, gain).expect("instrument contact step failed");
    }

    /// Sample the receiver pressure [Pa] at 48 kHz. Failures are returned
    /// by the mechanical solver and retain its ordinary retry requirements.
    pub fn read_pressure(&mut self, out: &mut [f32]) -> Result<(), crate::ContactSolveError> {
        self.try_render(out, 1.0)
    }

    /// Pressures [Pa] at the receivers after the first, at the last frame read. None for a body that stands free:
    /// its further receivers are parts of the first ([`Live::heard_round`]).
    pub fn other_pressures(&self) -> impl Iterator<Item = f64> + '_ {
        self.others.iter().filter(|_| self.round.is_none()).map(|other| other.1)
    }

    /// Render pressure times the receiver sensitivity, propagating mechanical
    /// refusals to the caller. A failed block may have advanced partway.
    /// Discard its samples and the failed state, or restore a known checkpoint.
    pub fn try_render(&mut self, out: &mut [f32], gain: f64) -> Result<(), crate::ContactSolveError> {
        if out.is_empty() { return Ok(()); }
        if self.asleep {
            out.fill(0.0);
            self.kinetic = 0.0;
            self.force = 0.0;
            for other in &mut self.others { other.1 = 0.0; }
            return Ok(());
        }
        let mut buf = [0.0f64; MAX_RECEIVERS];
        let receivers = 1 + self.others.len();
        let mut force = 0.0f64;
        let mut remaining = out;
        while !remaining.is_empty() && !self.asleep {
            let frames = (SLEEP_FRAMES - self.sleep_frames).min(remaining.len());
            let (block,tail) = remaining.split_at_mut(frames);
            remaining = tail;
            let mut peak = 0.0_f64;
            let mut contact_force = 0.0_f64;
            for o in block {
                // A solver slower than the output is stepped on the first of a step's frames only.
                let steps = if self.phase == 0 { self.oversample } else { 0 };
                for sub in 0..steps {
                    self.ins.try_step(&mut buf[..receivers])?;
                    for &(_, contact) in self.strikers.iter().chain(self.kinds.iter().flat_map(|k| &k.1)) {
                        contact_force = contact_force.max(self.ins.contacts[contact].force);
                    }
                    self.heard.push(buf[0], sub == 0);
                    for (other, &pressure) in self.others.iter_mut().zip(&buf[1..]) { other.0.push(pressure, sub == 0); }
                }
                let mut sample = self.heard.frame(self.phase);
                for other in &mut self.others { other.1 = other.0.frame(self.phase); }
                if let Some(round) = &mut self.round {
                    sample = round.sum(std::iter::once(sample).chain(self.others.iter().map(|other| other.1)));
                }
                self.phase = (self.phase + 1) % self.frames_per_step;
                *o = (sample * gain) as f32;
                peak = peak.max(sample.abs());
            }
            force = force.max(contact_force);
            self.sleep_frames += frames;
            self.sleep_peak = self.sleep_peak.max(peak);
            self.sleep_force = self.sleep_force.max(contact_force);
            if self.sleep_frames == SLEEP_FRAMES {
                self.kinetic = self.kinetic_energy();
                self.ke_peak = self.ke_peak.max(self.kinetic);
                let pedal_moving = self.pedal.as_ref().is_some_and(|p| self.ins.time() < p.transition_end);
                if self.suspend_when_quiet && !pedal_moving && self.kinetic <= 1e-7*self.ke_peak && self.sleep_peak < 3e-4 && self.sleep_force == 0.0 {
                    self.quiet_samples += SLEEP_FRAMES;
                    if self.quiet_samples as f64 >= QUIET_S*OUT_RATE {
                        self.asleep = true;
                        self.ke_peak = 0.0;
                        self.phase = 0;
                        self.heard.clear();
                        for other in &mut self.others { other.0.clear(); other.1 = 0.0; }
                        if let Some(round) = &mut self.round { round.clear(); }
                    }
                } else { self.quiet_samples = 0; }
                self.sleep_frames = 0;
                self.sleep_peak = 0.0;
                self.sleep_force = 0.0;
            }
        }
        if self.asleep { remaining.fill(0.0); self.kinetic = 0.0; }
        else if self.sleep_frames != 0 { self.kinetic = self.kinetic_energy(); }
        self.force = force;
        Ok(())
    }

    fn kinetic_energy(&self) -> f64 {
        let k = self.ins.k();
        let mut ke = 0.0;
        for (index, b) in self.ins.bodies.iter().enumerate() {
            if b.n < 2 && !self.pedal.as_ref().is_some_and(|p| p.patch.iter().any(|t| t.0 == index)) {
                continue;
            }
            for ((m, w), wp) in b.mass.iter().zip(&b.w).zip(&b.wp) {
                let v = (w - wp) / k;
                ke += 0.5 * m * v * v;
            }
        }
        ke
    }

    /// Node positions of the struck surface (x, y pairs, metres from its centre).
    pub fn surface_xy(&self) -> Vec<f32> {
        self.body_xy(self.target)
    }

    /// Node positions of any body, by its place among [`Instrument::bodies`] (x, y pairs, metres from its centre).
    ///
    /// # Panics
    /// If there is no such body, as this and the two functions below index the list.
    pub fn body_xy(&self, body: usize) -> Vec<f32> {
        self.ins.bodies[body].xy.iter().flat_map(|p| [p[0] as f32, p[1] as f32]).collect()
    }

    /// Grid spacing of the struck surface [m].
    pub fn surface_h(&self) -> f64 {
        self.ins.bodies[self.target].h
    }

    /// Transverse velocity of every node of the struck surface [m/s].
    pub fn surface_velocity(&self) -> Vec<f32> {
        self.body_velocity(self.target)
    }

    /// Transverse velocity of every node of any body [m/s].
    pub fn body_velocity(&self, body: usize) -> Vec<f32> {
        let b = &self.ins.bodies[body];
        let ik = 1.0 / self.ins.k();
        b.w.iter().zip(&b.wp).map(|(a, c)| ((a - c) * ik) as f32).collect()
    }

    /// Transverse displacement of every node of the struck surface [m].
    pub fn surface_displacement(&self) -> Vec<f32> {
        self.body_displacement(self.target)
    }

    /// Transverse displacement of every node of any body [m].
    pub fn body_displacement(&self, body: usize) -> Vec<f32> {
        self.ins.bodies[body].w.iter().map(|&a| a as f32).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g1_push_pull_actuator_closes_momentum_and_mechanical_work() {
        let mut ins = Instrument::new(4096.);
        let a = ins.add(Body::point("carriage", 2.));
        let b = ins.add(Body::point("counterweight", 4.));
        let mut port = ForceActuator::attach(&mut ins, &[(a, 0, 1.), (b, 0, -1.)]).unwrap();
        let dt = ins.k();
        let mut work = 0.;
        let mut previous = 0.;
        let mut impulse = 0.;
        port.schedule(&mut ins, 8., 4. * dt).unwrap();
        for (n, force) in [0., 2., 4., 6., 3., 0., -3., -6.].into_iter().enumerate() {
            if n == 2 { assert!(!port.schedule(&mut ins, 8., 4. * dt).unwrap()); }
            if n == 3 { assert!(port.schedule(&mut ins, -6., 4. * dt).unwrap()); }
            let now = port.displacement_m(&ins).unwrap();
            ins.try_step(&mut []).unwrap();
            let next = port.displacement_m(&ins).unwrap();
            work += 0.5 * force * (next - previous);
            previous = now;
            impulse += dt * force;
            let momentum = |b: &Body| b.mass[0] * (b.w[0] - b.wp[0]) / dt;
            assert!((momentum(&ins.bodies[a]) - impulse).abs() < 1e-16);
            assert!((momentum(&ins.bodies[b]) + impulse).abs() < 1e-16);
            let kinetic = 0.5 * impulse * impulse * (1. / 2. + 1. / 4.);
            assert!((work - kinetic).abs() < 1e-18);
        }
    }

    #[test]
    fn g0_failed_force_command_does_not_retarget_the_first_node() {
        let mut ins = Instrument::new(48_000.);
        let a = ins.add(Body::point("input", 1.));
        let b = ins.add(Body::point("output", 1.));
        assert!(ForceActuator::attach(&mut ins, &[(a, 0, 1.), (b, 1, 1.)]).is_err());
        assert!(ForceActuator::attach(&mut ins, &[(a, 0, 1.), (a, 0, -1.)]).is_err());
        assert!(ins.drives.is_empty());
        let mut port = ForceActuator::attach(&mut ins, &[(a, 0, 1.), (b, 0, -2.)]).unwrap();
        port.schedule(&mut ins, 1., 0.1).unwrap();
        let held = ins.drives[0].knots.clone();
        assert!(port.schedule(&mut ins, f64::MAX, 0.).is_err());
        assert_eq!(ins.drives[0].knots, held);
        ins.drives[1].body = a;
        assert!(port.schedule(&mut ins, 0., 0.).is_err());
        assert_eq!(ins.drives[0].knots, held);
        assert!(port.displacement_m(&ins).is_err());
    }

    /// G0/G3. A clamped inspection cover driven by a point load or by an
    /// independent probe. There is no preset, instrument label or target pitch.
    #[test]
    fn inspection_cover_has_independent_probe_and_bidirectional_actuator() {
        let mut ins = Instrument::new(OUT_RATE);
        let probe = ins.add(Body::point("drop probe", 0.005));
        let spec = PlateSpec {
            radius: 0.10, hole: 0.0, grid: 0.012, edge: Edge::Clamped,
            thickness: &|_| 0.0005, rest_height: &|_| 0.0,
            young: 2.2e9, poisson: 0.35, density: 1200.0, tension: 0.0,
            bending: true, nonlinear: Nonlinear::None,
            t60: [(0.0, 0.0); 2], // unused by plate_without_surface_loss
            support: None, muffle: None,
        };
        let surface = ins.add(Body::plate_without_surface_loss("inspection cover", &spec).unwrap());
        let centre = ins.bodies[surface].node_at(0.0, 0.0).unwrap();
        ins.mics.push(Mic::new([0.0, 0.0, 0.15]));
        let impact = SurfaceImpact {
            surface, probe, radius_m: spec.radius, footprint_m: 0.0, clearance_m: 0.0001,
            interface: ImpactInterface::Create(Law::Power { k: 3e6, alpha: 1.5, mu: 0.0 }),
        };
        assert!(Live::from_assembly(ins.clone(), impact, Some((surface, usize::MAX)), 0.0).is_err());
        let mut idle = Live::from_assembly(ins, impact, Some((surface, centre)), 0.0).unwrap();
        let mut up = idle.clone();
        let mut down = idle.clone();
        let mut struck = idle.clone();
        let mut pressure = [0.0; 256];
        idle.strike(0.0, 0.0, 0.0);
        idle.strike(0.0, 0.0, -1.0);
        idle.strike(f64::NAN, 0.0, 1.0);
        idle.render(&mut pressure, 1.0);
        assert_eq!(idle.strokes, 0);
        assert_eq!(pressure, [0.0; 256]);

        let mut opposite = [0.0; 256];
        up.schedule_force(0.01, 0.001).unwrap();
        down.schedule_force(-0.01, 0.001).unwrap();
        up.render(&mut pressure, 1.0);
        down.render(&mut opposite, 1.0);
        assert!(pressure.iter().any(|&p| p != 0.0));
        assert!(pressure.iter().zip(opposite).all(|(p, q)| p.is_finite() && *p == -q));
        assert_eq!(up.strokes, 0);

        assert!(struck.launch_probe(&[(centre, 0.8)], 0.5).is_err());
        assert!(struck.launch_probe(&[(usize::MAX, 1.0)], 0.5).is_err());
        assert!(struck.launch_probe(&[(centre, 1.0)], f64::MAX).is_err());
        assert_eq!(struck.strokes, 0);
        struck.launch_probe(&[(centre, 1.0)], 0.5).unwrap();
        struck.render(&mut pressure, 1.0);
        assert!(struck.force > 0.0 && struck.kinetic > 0.0);
        assert!(pressure.iter().all(|p| p.is_finite()) && pressure.iter().any(|&p| p != 0.0));
        assert_eq!(struck.target, 1);
        assert_eq!(struck.strokes, 1);

        // Free flight longer than the browser idle interval must still reach
        // the structure. A dormant or minimum-speed probe fails this check.
        idle.launch_probe(&[(centre, 1.0)], 0.00025).unwrap();
        let mut flight = vec![0.0; 18_000];
        idle.read_pressure(&mut flight).unwrap();
        assert_eq!(idle.force, 0.0);
        assert!(flight.iter().all(|&v| v == 0.0));
        assert!(!idle.asleep());
        idle.read_pressure(&mut flight[..2_048]).unwrap();
        assert!(idle.force > 0.0 && flight[..2_048].iter().any(|&v| v != 0.0));
    }

    #[test]
    fn every_live_hihat_uses_the_same_area_scaled_rim_law_as_offline() {
        let coefficients = |law| {
            let Law::Power { k, alpha, mu } = law;
            (k, alpha, mu)
        };
        assert_eq!(coefficients(*kit::HIHAT_RIM_LAW), (2.0e9, 1.5, 0.08));
        for scale in [4.0, 7.0] {
            let offline = kit::hihat_scaled(0.002, 0.0, &[(0.0, 2.5)], scale).unwrap();
            let expected = (2.0e9 * scale * scale, 1.5, 0.08);
            assert!(!offline.instrument.contacts.is_empty());
            let strike = offline.instrument.contacts.len() - 1;
            let expected_striker = coefficients(offline.instrument.contacts[strike].law);
            assert_eq!(expected_striker, coefficients(kit::hertz_stick(0.004, BRONZE.0, BRONZE.1)),
                "the source hi-hat uses a 4 mm tip independently of live/native agreement");
            let legacy_striker = coefficients(kit::hertz_stick(0.005, BRONZE.0, BRONZE.1));
            assert_ne!(expected_striker, legacy_striker, "the old generic tip must not satisfy native hi-hat parity");
            for contact in &offline.instrument.contacts[..strike] {
                assert_eq!(coefficients(contact.law), expected);
            }
            for name in ["hihat", "hihat-open", "hihat-closed"] {
                let live = Live::new(name, scale).unwrap();
                let rims = &live.ins.contacts[..live.strikers[0].1];
                assert_eq!(rims.len(), strike, "{name}@{scale}");
                for contact in rims {
                    assert_eq!(coefficients(contact.law), expected, "{name}@{scale}");
                }
                assert_eq!(coefficients(live.ins.contacts[live.strikers[0].1].law), expected_striker,
                    "native/live striker contact mismatch for {name}@{scale}");
            }
        }
    }

    #[test]
    fn uncontrolled_shared_hihat_matches_fixed_open_pressure_and_clock() {
        let mut shared = Live::with_hihat_pedal(7.0, 0.0).unwrap();
        let mut fixed = Live::new("hihat-open", 7.0).unwrap();
        assert_eq!(shared.ins.rate, fixed.ins.rate);
        assert_eq!(shared.ins.step_index, fixed.ins.step_index);
        for live in [&mut shared, &mut fixed] {
            live.strike(0.85 * live.radius, 0.0, 2.5);
        }
        let (mut a, mut b) = (vec![0.0; 8192], vec![0.0; 8192]);
        shared.render(&mut a, 1.0);
        fixed.render(&mut b, 1.0);
        assert!(a.iter().any(|v| *v != 0.0));
        assert_eq!(a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "an unused pedal must not change contact policy, clock or pressure");
    }

    #[test]
    fn shared_hihat_pedal_changes_force_without_resetting_ringing_state() {
        let mut live = Live::with_hihat_pedal(7.0, 0.0).unwrap();
        live.strike(0.85 * live.radius, 0.0, 2.5);
        live.render(&mut [0.0; 1024], 1.0);
        let state: Vec<_> = live.ins.bodies.iter().map(|b| (b.w.clone(), b.wp.clone())).collect();
        let rings: Vec<_> = live.ins.mics.iter().map(|m| m.ring.clone()).collect();
        let (step, strokes, bodies, contacts) = (live.ins.step_index, live.strokes,
            live.ins.bodies.len(), live.ins.contacts.len());
        let now = live.ins.time();
        live.set_hihat_pedal(80.0, 0.04).unwrap();
        let pedal = live.pedal.as_ref().unwrap();
        let drive = &live.ins.drives[pedal.drive];
        assert_eq!(drive.at(now), 0.0);
        assert!((drive.at(now + 0.02) + 40.0).abs() < 1e-10);
        assert_eq!(drive.at(now + 0.04), -80.0);
        assert_eq!(live.ins.step_index, step);
        assert_eq!(live.strokes, strokes, "pedal motion must not invent a stick stroke");
        assert_eq!(live.ins.bodies.len(), bodies);
        assert_eq!(live.ins.contacts.len(), contacts);
        assert_eq!(live.ins.bodies.iter().map(|b| (b.w.clone(), b.wp.clone())).collect::<Vec<_>>(), state);
        assert_eq!(live.ins.mics.iter().map(|m| m.ring.clone()).collect::<Vec<_>>(), rings);

        let mut control = live.clone();
        control.set_hihat_pedal(0.0, 0.0).unwrap();
        let mut copy = live.clone();
        let (mut a, mut b, mut unclosed) = (vec![0.0; 4096], vec![0.0; 4096], vec![0.0; 4096]);
        live.render(&mut a, 1.0);
        let mut at = 0;
        for count in [1, 127, 511, 2048, 1409] {
            copy.render(&mut b[at..at + count], 1.0);
            at += count;
        }
        control.render(&mut unclosed, 1.0);
        assert!(a.iter().all(|x| x.is_finite()));
        assert_eq!(a, b, "copies must retain force ramps across arbitrary output blocks");
        assert_ne!(a, unclosed, "a closure must affect the same ringing cymbals");
        let rod = live.pedal.as_ref().unwrap().patch[0].0;
        assert_ne!(live.ins.bodies[rod].w, control.ins.bodies[rod].w);
    }

    #[test]
    fn repeated_hihat_target_keeps_its_finish_time_but_a_new_duration_replaces_it() {
        let mut live = Live::with_hihat_pedal(7.0, 0.0).unwrap();
        live.set_hihat_pedal(80.0, 0.12).unwrap();
        let drive = live.pedal.as_ref().unwrap().drive;
        let original = live.ins.drives[drive].knots.clone();
        live.render(&mut [0.0; 512], 1.0);
        assert!(live.ins.time() > original[0].0);
        let mut uninterrupted = live.clone();
        live.set_hihat_pedal(80.0, 0.12).unwrap();
        assert_eq!(live.ins.drives[drive].knots, original,
            "repeated closed-note events must not keep postponing closure");
        assert_eq!(live.pedal.as_ref().unwrap().transition_end, original[1].0);
        let (mut a, mut b) = ([0.0; 512], [0.0; 512]);
        live.render(&mut a, 1.0);
        uninterrupted.render(&mut b, 1.0);
        assert_eq!(a, b, "a repeated target must preserve the physical trajectory");

        let now = live.ins.time();
        let current = live.ins.drives[drive].at(now);
        live.set_hihat_pedal(80.0, 0.04).unwrap();
        assert_eq!(live.ins.drives[drive].knots, vec![(now, current), (now + 0.04, -80.0)]);
        assert_eq!(live.pedal.as_ref().unwrap().transition_seconds, 0.04);
    }

    #[test]
    fn hihat_preparation_retains_resolved_material_and_atmosphere_authority() {
        let source = fs_material::gas_species::input::read_gas_record(
            &mut "mixture 293.15 100000 mole 2 N2 0.6 CO2 0.4".split_ascii_whitespace(),
            None, None).unwrap();
        // A polymer pair is only a source-retention control, not a bronze preset.
        let film = include_bytes!("../packs/head-film-pet-mylar-dupont-matsuzawa1959.fsmatpk");
        let materials = KitMaterials::from_packs_at_temperature(
            film, &[], film, "T", 293.15, 9e-6, 0.005, 0.05).unwrap();
        let mut live = Live::with_resolved_atmosphere("hihat", 7.0, source.clone(), Some(materials)).unwrap();
        let authority = live.atmosphere_source.as_ref().unwrap().clone();
        let material_authority = live.ins.materials.as_ref().unwrap().clone();
        let state = live.ins.bodies.iter().map(|body| (body.w.clone(), body.wp.clone())).collect::<Vec<_>>();
        let step = live.ins.step_index;
        live.prepare_hihat_pedal(0.0).unwrap();
        assert!(Arc::ptr_eq(&authority, live.atmosphere_source.as_ref().unwrap()));
        assert!(Arc::ptr_eq(&material_authority, live.ins.materials.as_ref().unwrap()));
        assert_eq!(live.atmosphere_source(), Some(&source));
        assert_eq!(live.ins.gas(), source.state());
        assert_eq!(live.ins.step_index, step, "an initially open pair needs no extra clock");
        assert_eq!(live.ins.bodies.iter().map(|body| (body.w.clone(), body.wp.clone())).collect::<Vec<_>>(), state);

        let mut loaded = Live::with_resolved_atmosphere("hihat", 7.0, source.clone(), None).unwrap();
        let authority = loaded.atmosphere_source.as_ref().unwrap().clone();
        loaded.prepare_hihat_pedal(80.0).unwrap();
        assert!(loaded.asleep());
        assert!(Arc::ptr_eq(&authority, loaded.atmosphere_source.as_ref().unwrap()));
        assert_eq!(loaded.ins.gas(), source.state());
        assert_eq!(loaded.strokes, 0);
        assert!(loaded.ins.contacts.iter().any(|contact| contact.active && contact.force > 0.0));
    }

    #[test]
    fn hihat_preparation_refuses_invalid_fixed_and_already_struck_instruments() {
        let mut live = Live::new("hihat", 7.0).unwrap();
        let drive = live.pedal.as_ref().unwrap().drive;
        let original = live.ins.drives[drive].knots.clone();
        let step = live.ins.step_index;
        for force in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(live.prepare_hihat_pedal(force).is_err());
            assert_eq!(live.ins.drives[drive].knots, original);
            assert_eq!(live.ins.step_index, step);
        }
        for name in ["kick", "hihat-open", "hihat-closed"] {
            assert!(Live::new(name, 7.0).unwrap().prepare_hihat_pedal(80.0).is_err());
        }
        live.strike(0.85 * live.radius, 0.0, 2.5);
        let mut control = live.clone();
        assert!(live.prepare_hihat_pedal(80.0).unwrap_err().contains("first strike"));
        let (mut a, mut b) = ([0.0; 1024], [0.0; 1024]);
        live.render(&mut a, 1.0);
        control.render(&mut b, 1.0);
        assert_eq!(a, b, "refusing late preparation must not erase a pending strike");
        assert!(a.iter().any(|sample| *sample != 0.0));
        assert!(live.prepare_hihat_pedal(0.0).is_err(), "rendering a strike does not permit preparation again");
    }

    #[test]
    fn g0_render_refusal_reaches_the_receiver_and_preserves_a_clean_copy() {
        let mut live = Live::new("hihat", 7.0).unwrap();
        live.set_hihat_pedal(80.0, 0.005).unwrap();
        let mut clean = live.clone();
        live.ins.friction_solver_controls.max_newton_iterations = 0;
        let mut output = [0.0; 2048];
        let failure = live.try_render(&mut output, 0.005).unwrap_err();
        assert!(failure.to_string().contains("joint contact"), "{failure}");
        let step = live.ins.step_index;
        assert_eq!(live.read_pressure(&mut output).unwrap_err(), failure);
        assert_eq!(live.ins.step_index, step);
        clean.try_render(&mut output, 0.005).unwrap();
        assert!(output.iter().all(|p| p.is_finite()));
    }

    #[test]
    fn initial_contact_refusal_returns_an_error_without_advancing_the_live_kit() {
        let mut live = Live::new("hihat", 7.0).unwrap();
        live.ins.friction_solver_controls.max_newton_iterations = 0;
        let before = live.clone();
        let error = live.prepare_hihat_pedal(80.0).unwrap_err();
        assert!(error.contains("hi-hat initial load failed") && error.contains("joint contact"), "{error}");
        assert_eq!(live.ins.step_index, before.ins.step_index);
        for (body, original) in live.ins.bodies.iter().zip(&before.ins.bodies) {
            assert_eq!(body.w, original.w);
            assert_eq!(body.wp, original.wp);
        }
        let rod = live.pedal.as_ref().unwrap().drive;
        assert_eq!(live.ins.drives[rod].knots, before.ins.drives[rod].knots);
        assert_eq!(live.asleep(), before.asleep());
    }

    #[test]
    fn failed_hihat_settle_keeps_the_original_state_and_force_program() {
        let mut live = Live::new("hihat", 7.0).unwrap();
        live.ins.prepare();
        // A corrupt delayed output must refuse preparation after stepping its
        // candidate, without publishing that candidate's advanced mechanics.
        live.ins.mics[0].ring.fill(f64::NAN);
        let before = live.clone();
        assert!(live.prepare_hihat_pedal(80.0).unwrap_err().contains("nonfinite"));
        assert_eq!(live.ins.step_index, before.ins.step_index);
        assert_eq!(live.ins.bodies.iter().map(|body| (body.w.clone(), body.wp.clone())).collect::<Vec<_>>(),
            before.ins.bodies.iter().map(|body| (body.w.clone(), body.wp.clone())).collect::<Vec<_>>());
        assert_eq!(live.ins.drives.iter().map(|drive| drive.knots.clone()).collect::<Vec<_>>(),
            before.ins.drives.iter().map(|drive| drive.knots.clone()).collect::<Vec<_>>());
        assert_eq!(live.ins.mics.iter().map(|mic| mic.ring.iter().map(|v| v.to_bits()).collect::<Vec<_>>()).collect::<Vec<_>>(),
            before.ins.mics.iter().map(|mic| mic.ring.iter().map(|v| v.to_bits()).collect::<Vec<_>>()).collect::<Vec<_>>());
        assert_eq!(live.pedal.as_ref().unwrap().transition_end, before.pedal.as_ref().unwrap().transition_end);
        assert_eq!((live.strokes, live.asleep, live.quiet_samples),
            (before.strokes, before.asleep, before.quiet_samples));
    }

    #[test]
    fn shared_hihat_initial_load_is_settled_on_one_rest_geometry() {
        let open = Live::with_hihat_pedal(7.0, 0.0).unwrap();
        let mut closed = Live::with_hihat_pedal(7.0, 80.0).unwrap();
        assert_eq!(open.ins.bodies.len(), closed.ins.bodies.len());
        assert_eq!(open.ins.contacts.len(), closed.ins.contacts.len());
        for (a, b) in open.ins.bodies.iter().zip(&closed.ins.bodies) {
            assert_eq!(a.origin, b.origin, "the pedal must move bodies, not change their rest gap");
            assert_eq!(a.rest_z, b.rest_z);
        }
        assert!(closed.ins.contacts.iter().any(|c| c.active && c.force > 0.0),
            "a closed initial load must actually reach the rims");
        assert_eq!(closed.strokes, 0);
        let pedal = closed.pedal.as_ref().unwrap();
        assert_eq!(closed.ins.drives[pedal.drive].at(closed.ins.time()), -80.0);
        assert!(closed.ins.time() >= 0.5);
        assert!(closed.asleep(), "held initial state must pass the ordinary quiet gate");

        let mut manual = Live::new("hihat", 7.0).unwrap();
        manual.set_hihat_pedal(80.0, 0.12).unwrap();
        let minimum = (0.5 * OUT_RATE).round() as usize;
        let limit = ((0.5 + 8.0) * OUT_RATE).round() as usize;
        let mut rendered = 0;
        let mut scratch = [0.0; 128];
        while rendered < minimum || !manual.asleep() {
            assert!(rendered < limit, "manual physical preparation exhausted its budget");
            let boundary = if rendered < minimum { minimum } else { limit };
            let count = scratch.len().min(boundary - rendered);
            manual.render(&mut scratch[..count], 1.0);
            assert!(scratch[..count].iter().all(|sample| sample.is_finite()));
            rendered += count;
        }
        assert_eq!(manual.ins.step_index, closed.ins.step_index);
        assert_eq!(manual.ins.mics.iter().map(|mic| mic.ring.clone()).collect::<Vec<_>>(),
            closed.ins.mics.iter().map(|mic| mic.ring.clone()).collect::<Vec<_>>());
        // Compare a fresh physical stroke, not only the now-quiet zero output.
        for live in [&mut manual, &mut closed] { live.strike(0.85 * live.radius, 0.0, 2.5); }
        let (mut a, mut b) = (vec![0.0; 1024], vec![0.0; 1024]);
        manual.render(&mut a, 1.0);
        closed.render(&mut b, 1.0);
        assert!(a.iter().any(|sample| *sample != 0.0));
        assert_eq!(a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            b.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "initial settling must retain the same causal output history as manual playback");
    }

    #[test]
    fn loaded_hihat_initial_states_are_quiet_with_their_force_and_contact_preserved() {
        for mut live in [Live::new("hihat-closed", 7.0).unwrap(),
            Live::with_hihat_pedal(7.0, 80.0).unwrap()] {
            assert!(live.asleep());
            assert_eq!(live.strokes, 0);
            assert!(live.ins.drives.iter().any(|drive| drive.at(live.ins.time()) == -80.0));
            assert!(live.ins.contacts.iter().any(|contact| contact.active && contact.force > 0.0),
                "quiescence must retain an actual loaded rim contact");
            let state = live.ins.bodies.iter().map(|body| (body.w.clone(), body.wp.clone())).collect::<Vec<_>>();
            let step = live.ins.step_index;
            let mut output = [1.0; 1024];
            live.render(&mut output, 1.0);
            assert!(output.iter().all(|sample| *sample == 0.0));
            assert_eq!(live.ins.step_index, step);
            assert_eq!(live.ins.bodies.iter().map(|body| (body.w.clone(), body.wp.clone())).collect::<Vec<_>>(), state);
            live.strike(0.85 * live.radius, 0.0, 2.5);
            assert!(!live.asleep());
            live.render(&mut output, 1.0);
            assert!(output.iter().all(|sample| sample.is_finite()));
            assert!(output.iter().any(|sample| *sample != 0.0));
        }
        // A drag while it settles brings the pair to the same rest, sooner. On its cards, whose rims lose energy
        // as they close: dry friction alone can hold the presets' pair in more than one tilt.
        let setup = crate::kit_cards::Setup { sweeps: Some(crate::ContactSweeps { most: 6, tolerance: 1e-3 }), ..Default::default() };
        let mut dragged = crate::kit_cards::playable("hihat", 7.0, &setup).unwrap();
        let mut played = dragged.clone();
        played.settling_drag = None;
        for live in [&mut dragged, &mut played] { live.prepare_hihat_pedal(80.0).unwrap(); }
        assert!(dragged.asleep() && dragged.ins.time() < played.ins.time(), "{} s against {} s", dragged.ins.time(), played.ins.time());
        let pressed = |live: &Live| live.ins.contacts.iter().filter(|c| c.active).map(|c| c.force).sum::<f64>();
        assert!((pressed(&dragged) / pressed(&played) - 1.0).abs() < 0.02, "{} N against {} N", pressed(&dragged), pressed(&played));
        for (a, b) in dragged.ins.bodies.iter().zip(&played.ins.bodies) {
            let far = b.w.iter().fold(0.0_f64, |m, w| m.max(w.abs()));
            let apart = a.w.iter().zip(&b.w).fold(0.0_f64, |m, (x, y)| m.max((x - y).abs()));
            assert!(apart <= 0.02 * far, "{} rests {apart:e} m off after a travel of {far:e} m", a.name);
        }
        let mut unfinished = Live::new("hihat", 7.0).unwrap();
        unfinished.set_hihat_pedal(80.0, 20.0).unwrap();
        let error = unfinished.settle_initial_hihat_load().unwrap_err();
        assert!(error.contains("did not become quiescent within 8.5 s"));
        assert!(!unfinished.asleep(), "an unfinished external drive cannot be treated as quiet");
        assert!((unfinished.ins.time() - 8.5).abs() < 1e-12);
    }

    #[test]
    fn shared_hihat_pedal_interruptions_are_force_continuous_and_held_commands_are_noops() {
        let mut live = Live::with_hihat_pedal(7.0, 0.0).unwrap();
        live.set_hihat_pedal(80.0, 0.01).unwrap();
        live.render(&mut [0.0; 240], 1.0);
        let now = live.ins.time();
        let pedal = live.pedal.as_ref().unwrap();
        let before = live.ins.drives[pedal.drive].at(now);
        assert!(before < 0.0 && before > -80.0, "the control must interrupt a real ramp");
        live.set_hihat_pedal(0.0, 0.02).unwrap();
        let pedal = live.pedal.as_ref().unwrap();
        assert_eq!(live.ins.drives[pedal.drive].at(now), before);
        assert_eq!(live.ins.drives[pedal.drive].at(now + 0.02), 0.0);
        live.render(&mut [0.0; 1024], 1.0);
        let pedal = live.pedal.as_ref().unwrap();
        let held = live.ins.drives[pedal.drive].knots.clone();
        let mut copy = live.clone();
        live.set_hihat_pedal(0.0, 0.5).unwrap();
        assert_eq!(live.ins.drives[live.pedal.as_ref().unwrap().drive].knots, held);
        let (mut a, mut b) = ([0.0; 256], [0.0; 256]);
        live.render(&mut a, 1.0);
        copy.render(&mut b, 1.0);
        assert_eq!(a, b, "repeating a held force must not restart its trajectory");
    }

    #[test]
    fn shared_hihat_pedal_wakes_sleep_and_retains_unfinished_ramps() {
        let mut live = Live::with_hihat_pedal(7.0, 0.0).unwrap();
        // An exactly resting state is sufficient for the native sleep decision.
        live.asleep = true;
        live.quiet_samples = 48_000;
        live.set_hihat_pedal(80.0, 1.0).unwrap();
        assert!(!live.asleep());
        assert_eq!(live.quiet_samples, 0);
        // Interrupt before the clock advances: this now has a future ramp endpoint
        // but identically zero force and motion. Only the pending-program guard
        // can keep the engine awake through the ordinary 300 ms quiet threshold.
        live.set_hihat_pedal(0.0, 1.0).unwrap();
        let step = live.ins.step_index;
        let mut out = vec![0.0; 16_384];
        live.render(&mut out, 1.0);
        assert!(out.iter().all(|v| *v == 0.0));
        assert!(live.ins.step_index > step);
        assert!(!live.asleep(), "an unfinished external force program cannot be skipped as silence");
        assert_eq!(live.strokes, 0);
        live.set_hihat_pedal(0.0, 0.0).unwrap();
        let pedal = live.pedal.as_ref().unwrap();
        assert_eq!(live.ins.drives[pedal.drive].knots, vec![(live.ins.time(), -0.0)]);
        assert!(live.kinetic_energy().is_finite());
    }

    #[test]
    fn shared_hihat_pedal_refuses_invalid_or_wrong_instrument_commands_atomically() {
        for initial in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(Live::with_hihat_pedal(7.0, initial).is_err());
        }
        let mut live = Live::with_hihat_pedal(7.0, 0.0).unwrap();
        let pedal = live.pedal.as_ref().unwrap();
        let original = live.ins.drives[pedal.drive].knots.clone();
        for (force, ramp) in [(-1.0, 0.0), (f64::NAN, 0.0), (f64::INFINITY, 0.0),
            (80.0, -1.0), (80.0, f64::NAN), (80.0, f64::INFINITY)] {
            assert!(live.set_hihat_pedal(force, ramp).is_err());
            assert_eq!(live.ins.drives[live.pedal.as_ref().unwrap().drive].knots, original);
        }
        for name in ["kick", "hihat-open", "hihat-closed"] {
            assert!(Live::new(name, 7.0).unwrap().set_hihat_pedal(80.0, 0.01).is_err(),
                "{name} must not accept control for a different physical rest geometry");
        }
    }

    /// G0/G3: two MIDI strikes before the next sample must not become just the last strike.
    #[test]
    fn simultaneous_impacts_survive_in_both_call_orders() {
        for (name, scale) in [("kick", 8.0), ("snare-off", 8.0), ("hihat-closed", 7.0)] {
            let template = Live::new(name, scale).unwrap();
            let a = (0.7 * template.radius, 0.1 * template.radius, 1.2);
            let b = (0.3 * template.radius, 0.0, 3.0);
            let render = |hits: &[(f64, f64, f64)]| {
                let mut p = template.clone();
                for &(x, y, speed) in hits {
                    p.strike(x, y, speed);
                }
                let mut out = vec![0.0f32; 4096];
                p.render(&mut out, 1.0);
                assert!(out.iter().all(|x| x.is_finite()), "{name}: non-finite impact");
                assert!(out.iter().any(|x| *x != 0.0), "{name}: inaudible control");
                out
            };
            let (single_a, single_b) = (render(&[a]), render(&[b]));
            assert_ne!(single_a, single_b, "{name}: controls must distinguish the impacts");
            assert_ne!(render(&[a, b]), single_b, "{name}: first impact was overwritten");
            assert_ne!(render(&[b, a]), single_a, "{name}: reversed first impact was overwritten");
        }
    }

    #[test]
    fn a_striker_still_approaching_its_first_contact_is_not_relaunched() {
        let mut p = Live::new("kick", 8.0).unwrap();
        p.strike(0.7 * p.radius, 0.1 * p.radius, 1.2);
        let (stick, contact) = p.strikers[0];
        p.render(&mut [0.0f32; 1], 1.0);
        assert_eq!(p.ins.contacts[contact].force, 0.0, "the first stick is still in flight");
        let old_position = p.ins.contacts[contact].a.clone();
        p.strike(0.3 * p.radius, 0.0, 3.0);
        assert_ne!(p.ins.strikes.last().unwrap().striker, stick);
        assert_eq!(p.ins.contacts[contact].a, old_position);
        assert_eq!(p.strikers.len(), 2);
        let mut copy = p.clone();
        let (mut a, mut b) = (vec![0.0f32; 4096], vec![0.0f32; 4096]);
        p.render(&mut a, 1.0);
        copy.render(&mut b, 1.0);
        assert!(a.iter().all(|x| x.is_finite()));
        assert_eq!(a, b, "an overlapping-impact clone must retain every striker");
    }

    #[test]
    fn adding_an_overlapping_striker_preserves_the_ringing_surface_and_microphones() {
        let mut p = Live::new("kick", 8.0).unwrap();
        p.strike(0.3 * p.radius, 0.0, 3.0);
        p.render(&mut [0.0f32; 256], 1.0);
        let rings = p.ins.mics.iter().map(|m| m.ring.clone()).collect::<Vec<_>>();
        assert!(rings.iter().flatten().any(|x| *x != 0.0), "the control must retain delayed sound");
        let surface = p.ins.bodies[p.target].w.clone();
        let history = p.ins.bodies[p.target].wp.clone();
        let step = p.ins.step_index;
        let bodies = p.ins.bodies.len();
        for _ in 0..3 {
            p.strike(0.6 * p.radius, 0.0, 2.0);
        }
        assert!(p.ins.bodies.len() > bodies);
        assert_eq!(p.ins.step_index, step, "striking cannot retime the score");
        assert_eq!(p.ins.bodies[p.target].w, surface);
        assert_eq!(p.ins.bodies[p.target].wp, history);
        assert_eq!(p.ins.mics.iter().map(|m| m.ring.clone()).collect::<Vec<_>>(), rings);
        assert!(p.ins.bodies[bodies..].iter().all(|b| b.n == 1 && !b.radiates));
        let mut out = [0.0f32; 512];
        p.render(&mut out, 1.0);
        assert!(out.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn released_slots_are_reused_without_stealing_a_pending_impact() {
        let mut p = Live::new("kick", 8.0).unwrap();
        for _ in 0..2 {
            p.strike(0.3 * p.radius, 0.0, 3.0);
        }
        p.render(&mut [0.0f32; 1], 1.0);
        // Put both point masses clear of the surface and moving away: no contact load or
        // pending launch remains, so subsequent impacts can reuse these physical slots.
        for &(stick, contact) in &p.strikers {
            p.ins.bodies[stick].w[0] = 1.0;
            p.ins.bodies[stick].wp[0] = 0.99;
            p.ins.contacts[contact].force = 0.0;
        }
        let bodies = p.ins.bodies.len();
        p.strike(0.2 * p.radius, 0.0, 1.0);
        p.strike(0.5 * p.radius, 0.0, 2.0);
        assert_eq!(p.ins.bodies.len(), bodies, "free slots should not accumulate");
        let pending = p.ins.strikes.iter().filter(|s| !s.done).collect::<Vec<_>>();
        assert_eq!(pending.len(), 2);
        assert_ne!(pending[0].striker, pending[1].striker);
        assert_ne!(pending[0].contact, pending[1].contact);
    }

    #[test]
    fn every_piece_builds_at_the_live_grid_strikes_and_falls_asleep() {
        for name in PIECES {
            let mut p = Live::new(name, 5.0).unwrap_or_else(|e| panic!("{name}: {e}"));
            p.strike(0.3 * p.radius, 0.0, 3.0);
            let mut blk = vec![0.0f32; 480];
            let mut peak = 0.0f32;
            for _ in 0..40 {
                p.render(&mut blk, 1.0);
                peak = blk.iter().fold(peak, |m, v| m.max(v.abs()));
                assert!(blk.iter().all(|v| v.is_finite()), "{name}: non-finite output");
            }
            assert!(peak > 1e-3, "{name}: stroke inaudible (peak {peak} Pa)");
            // long enough for the kick and the snare to die away and stop being stepped
            if matches!(name, "kick" | "snare" | "snare-off") {
                for _ in 0..800 {
                    p.render(&mut blk, 1.0);
                }
                assert!(p.asleep(), "{name}: still awake after 8.4 s (kinetic {:.3e} J)", p.kinetic);
                p.strike(0.0, 0.0, 2.0);
                assert!(!p.asleep());
            }
        }
    }

    /// `Live` exists only after its constructor has stepped the whole settle, so no stroke can reach a
    /// snare whose wires are still coming on, in the piece or in a clone of it.
    #[test]
    fn no_stroke_can_land_before_the_snare_wires_are_on() {
        let live = Live::new("snare", 8.0).unwrap();
        assert!(!live.ins.load_is_coming_on());
        assert!(!live.clone().ins.load_is_coming_on());
    }

    /// A clone, taken settled or mid-ring, renders bit for bit what the original goes on to render.
    #[test]
    fn a_clone_renders_what_the_original_would() {
        for name in PIECES {
            let mut a = Live::new(name, 8.0).unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut b = a.clone();
            let (mut x, mut y) = (vec![0.0f32; 128], vec![0.0f32; 128]);
            for k in 0..240 {
                if k % 60 == 0 {
                    // the second pair is cloned mid-ring, after two strokes
                    if k == 120 {
                        b = a.clone();
                    }
                    a.strike(0.3 * a.radius, 0.0, 3.0);
                    b.strike(0.3 * b.radius, 0.0, 3.0);
                }
                a.render(&mut x, 1.0);
                b.render(&mut y, 1.0);
                let same = x.iter().zip(&y).all(|(p, q)| p.to_bits() == q.to_bits());
                assert!(same && a.kinetic.to_bits() == b.kinetic.to_bits() && a.force.to_bits() == b.force.to_bits(), "{name}: block {k} differs");
            }
        }
    }
}
